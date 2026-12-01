"""
CLI command for evaluating a trained model checkpoint.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer


def eval_model(
    checkpoint: Annotated[Path, typer.Argument(help="Path to saved model checkpoint directory.")],
    pdbs: Annotated[Path, typer.Option(help="Directory with PDB/CIF test structures.")] = Path(
        "data/structures"
    ),
    data: Annotated[Path | None, typer.Option(help="CSV with pdb_id and affinity columns.")] = None,
    device: Annotated[str, typer.Option(help="Device: cuda, cpu, mps.")] = "cpu",
    max_seq_len: Annotated[int, typer.Option(help="Max sequence length.")] = 256,
    batch_size: Annotated[int, typer.Option(help="Evaluation batch size.")] = 1,
    json_output: Annotated[bool, typer.Option("--json", help="Output as JSON.")] = False,
):
    """Evaluate a trained model checkpoint on test data."""
    import json

    if not checkpoint.exists():
        raise typer.BadParameter(f"Checkpoint not found: {checkpoint}")

    from molfun.models.structure import MolfunStructureModel

    if not json_output:
        typer.echo(f"Loading model from {checkpoint}...")
    model = MolfunStructureModel.from_checkpoint(str(checkpoint), device=device)

    featurizer = None
    if model.name == "openfold":
        from molfun.backends.openfold import OpenFoldFeaturizer

        featurizer = OpenFoldFeaturizer(model._config, max_seq_len=max_seq_len)
    if data is None and model._head_name != "structure":
        raise typer.BadParameter("--data with labels is required to evaluate a property head")
    loader = _build_eval_loader(pdbs, data, max_seq_len, batch_size, featurizer)
    if not json_output:
        typer.echo(f"Evaluating on {len(loader.dataset)} samples...")

    from molfun.benchmarks.evaluator import evaluate_finetuned_model

    metrics = evaluate_finetuned_model(model, loader)

    if json_output:
        typer.echo(json.dumps(metrics, indent=2))
    else:
        typer.echo(f"\n{'─' * 40}")
        typer.echo("  Evaluation Results")
        typer.echo(f"{'─' * 40}")
        for k, v in metrics.items():
            typer.echo(f"  {k:20s}: {v}")
        typer.echo(f"{'─' * 40}")


def _build_eval_loader(
    pdbs: Path, data_csv: Path | None, max_seq_len: int, batch_size: int, featurizer=None
):
    from torch.utils.data import DataLoader

    if data_csv is not None:
        from molfun.data import AffinityDataset

        dataset = AffinityDataset.from_csv(
            str(data_csv), str(pdbs), fmt="auto", max_seq_len=max_seq_len, featurizer=featurizer
        )
        return DataLoader(
            dataset, batch_size=batch_size, shuffle=False, collate_fn=AffinityDataset.collate_fn
        )
    elif pdbs.exists() and pdbs.is_dir():
        from molfun.data.datasets.structure import StructureDataset, collate_structure_batch

        pdb_paths = sorted(pdbs.glob("*.pdb")) + sorted(pdbs.glob("*.cif"))
        if not pdb_paths:
            raise typer.BadParameter(f"No PDB/CIF files found in {pdbs}")
        dataset = StructureDataset(
            pdb_paths=pdb_paths, max_seq_len=max_seq_len, featurizer=featurizer
        )
        return DataLoader(
            dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_structure_batch
        )
    else:
        raise typer.BadParameter(f"Provide --data CSV or PDB directory. Path not found: {pdbs}")
