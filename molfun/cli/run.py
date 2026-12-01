"""
CLI command for running pipeline recipes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer


def _data_summary(dataset) -> str:
    return f"{len(dataset)} valid rows · {len(set(dataset.protein_groups()))} distinct proteins"


def run(
    recipe: Annotated[Path, typer.Argument(help="Path to YAML recipe file.")],
    from_step: Annotated[str | None, typer.Option("--from", help="Resume from this step.")] = None,
    state_file: Annotated[
        Path | None, typer.Option("--state", help="Load state from JSON (for --from).")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print steps without executing.")
    ] = False,
    data: Annotated[Path | None, typer.Option(help="Input CSV or TSV.")] = None,
    id_col: Annotated[str | None, typer.Option(help="Protein ID column.")] = None,
    target_col: Annotated[str | None, typer.Option(help="Property or class column.")] = None,
    sequence_col: Annotated[str | None, typer.Option(help="Protein sequence column.")] = None,
    structures: Annotated[
        Path | None, typer.Option(help="Directory of structures named by ID.")
    ] = None,
    structure_path_col: Annotated[
        str | None, typer.Option(help="Column of paths relative to the table.")
    ] = None,
    check_data: Annotated[
        bool, typer.Option(help="Validate the table and planned split, then exit.")
    ] = False,
    device: Annotated[str, typer.Option(help="Override device for all steps.")] = "cpu",
    workers: Annotated[int, typer.Option("-w", help="Override download workers.")] = 4,
    verbose: Annotated[bool, typer.Option("-v", help="Verbose logging.")] = False,
):
    """Run a pipeline from a YAML recipe file."""
    import logging

    if verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(message)s")
    else:
        logging.basicConfig(level=logging.INFO, format="%(message)s")

    if not recipe.exists() and recipe.parent == Path("recipes"):
        from importlib.resources import files

        packaged = files("molfun").joinpath("recipes", recipe.name)
        if packaged.is_file():
            recipe = Path(str(packaged))
    if not recipe.exists():
        typer.echo(f"Recipe not found: {recipe}", err=True)
        raise typer.Exit(code=1)

    from molfun.pipelines import Pipeline

    overrides = {"device": device, "workers": workers}
    pipeline = Pipeline.from_yaml(str(recipe), **overrides)

    from molfun.pipelines.steps import load_dataset_step, split_sklearn_step

    columns = {
        "pdb_id_col": id_col,
        "target_col": target_col,
        "sequence_col": sequence_col,
        "structure_path_col": structure_path_col,
    }
    columns = {k: v for k, v in columns.items() if v is not None}
    inputs = [
        s
        for s in pipeline.steps
        if s.fn is load_dataset_step and not s.skip and s.config.get("source", "csv") == "csv"
    ]
    changing_inputs = bool(data or structures or columns)
    if changing_inputs or check_data:
        if len(inputs) != 1:
            raise typer.BadParameter("Data options require a recipe with one CSV/TSV input")
        if from_step and from_step != inputs[0].name:
            raise typer.BadParameter("Run the data loading step when supplying new data")
    if check_data and dry_run:
        raise typer.BadParameter("Choose --check-data or --dry-run")
    if len(inputs) == 1:
        loader = inputs[0]
        loader.config.update(columns)
        if columns:
            loader.config["required_columns"] = list(columns.values())
        if data:
            loader.config["targets_file"] = str(data)
        if structures:
            loader.config["pdb_dir"] = str(structures)
        split = next((s for s in pipeline.steps if s.fn is split_sklearn_step and not s.skip), None)
        if split:
            loader.config["holdout_check"] = (
                split.config.get("val_frac", 0.2),
                split.config.get("seed", 42),
            )

        def report(name, state, result):
            if name == loader.name and result.error is None:
                typer.echo(_data_summary(state["dataset"]))

        pipeline.hooks["on_step_end"] = report
        if check_data:
            try:
                validated = load_dataset_step(loader.config)
            except (OSError, ValueError, KeyError) as exc:
                typer.echo(str(exc), err=True)
                raise typer.Exit(1) from exc
            typer.echo(_data_summary(validated["dataset"]))
            return

    if dry_run:
        typer.echo(f"\nPipeline: {recipe.name}")
        typer.echo(f"Steps ({len(pipeline.steps)}):\n")
        for i, step in enumerate(pipeline.steps, 1):
            skip = " [SKIP]" if step.skip else ""
            config_preview = ""
            if step.config:
                items = [
                    f"{k}={v}" for k, v in step.config.items() if k not in ("device", "workers")
                ]
                if items:
                    config_preview = f"  ({', '.join(items[:5])})"
            typer.echo(f"  {i}. {step.name}{skip}{config_preview}")
        typer.echo("")
        raise typer.Exit()

    state = {}
    if state_file and state_file.exists():
        import json

        state = json.loads(state_file.read_text())
        typer.echo(f"Loaded state from {state_file} ({len(state)} keys)")

    typer.echo(f"\nRunning pipeline: {recipe.name}")
    typer.echo(f"Steps: {' → '.join(pipeline.step_names)}\n")

    try:
        if from_step:
            typer.echo(f"Resuming from step '{from_step}'...")
            result = pipeline.run_from(from_step, state)
        else:
            result = pipeline.run(state)
    except Exception as e:
        typer.echo(f"\nPipeline failed: {e}", err=True)
        raise typer.Exit(code=1)

    results = result.get("_pipeline_results", [])
    typer.echo(f"\n{'─' * 50}")
    typer.echo("  Pipeline complete")
    typer.echo(f"{'─' * 50}")
    for r in results:
        status = "SKIP" if r.skipped else ("FAIL" if r.error else "OK")
        typer.echo(f"  {r.name:20s} {status:6s} {r.elapsed_s:.1f}s")

    metrics = result.get("eval_metrics")
    if metrics:
        typer.echo("\n  Eval metrics:")
        for k, v in metrics.items():
            if isinstance(v, float):
                typer.echo(f"    {k:20s}: {v:.6f}")
            else:
                typer.echo(f"    {k:20s}: {v}")

    typer.echo("")
