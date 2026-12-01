"""Small CLI runs of the shipped recipes. OpenFold cases use an optional local cache."""

import json
import math
import os
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from typer.testing import CliRunner

from molfun.cli import app
from molfun.ml.io import load_model

RECIPES = Path(__file__).resolve().parents[2] / "recipes"
KINASES = ["1a9u", "1aq1", "1hck", "4bco"]
GPCR = ["2rh1", "3eml", "3pbl", "4dkl"]


def run_recipe(recipe, tmp_path, device="cpu", data_args=()):
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe))
    result = CliRunner().invoke(app, ["run", str(path), "--device", device, *data_args])
    assert result.exit_code == 0, (result.output, result.exception)


@pytest.mark.parametrize("name", ["affinity_rf", "family_classifier_svm"])
def test_sequence_recipe(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recipe = yaml.safe_load((RECIPES / f"{name}.yaml").read_text())
    steps = {step["name"]: step.get("config", {}) for step in recipe["steps"]}
    data = steps["load_data"]
    rng = random.Random(42)
    seqs = ["".join(rng.choices("ARNDCQEGHILKMFPSTWYV", k=16)) for _ in range(24)]
    labels = [
        str(i % 7) if name == "affinity_rf" else ("odd", "even")[i % 2] for i in range(len(seqs))
    ]
    csv = Path(data["targets_file"])
    csv.parent.mkdir()
    csv.write_text(
        f"sequence,{data['target_col']}\n" + "".join(f"{seq},{y}\n" for seq, y in zip(seqs, labels))
    )
    if name == "affinity_rf":
        steps["train"]["n_estimators"] = 8
    run_recipe(recipe, tmp_path)
    model = load_model(steps["save"]["model_path"])
    predictions = model.predict(seqs[:2])
    if name == "affinity_rf":
        assert np.isfinite(predictions).all()
    else:
        assert set(predictions) <= set(labels)
    split = json.loads((Path(recipe["checkpoint_dir"]) / "state_after_split.json").read_text())
    assert set(split["indices_train"]).isdisjoint(split["indices_test"])


@pytest.mark.parametrize("name", ["kinase_finetune", "gpcr_quick", "stability_head"])
def test_openfold_recipe(name, tmp_path, monkeypatch):
    cache = os.getenv("MOLFUN_SMOKE_CACHE")
    if not cache:
        pytest.skip("Set MOLFUN_SMOKE_CACHE to the local OpenFold weights and mmCIF fixtures")
    from molfun.hub import registry

    cache = Path(cache).resolve()
    device = os.getenv("MOLFUN_SMOKE_DEVICE", "cpu")
    ids = GPCR if name == "gpcr_quick" else KINASES
    assert (cache / "weights/openfold/finetuning_ptm_2.pt").is_file()
    assert all((cache / f"{pid}.cif").is_file() for pid in ids)
    monkeypatch.setattr(registry, "_WEIGHTS_DIR", cache / "weights")
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(42)
    recipe = yaml.safe_load((RECIPES / f"{name}.yaml").read_text())
    steps = {step["name"]: step.setdefault("config", {}) for step in recipe["steps"]}
    data_args = []
    if name == "stability_head":
        inputs = tmp_path / "measurements"
        inputs.mkdir()
        csv = inputs / "measurements.tsv"
        rows = ["sample\tfile\tmeasured"]
        for i, pid in enumerate(ids):
            folder = inputs / str(i % 2)
            folder.mkdir(exist_ok=True)
            filename = folder / f"{pid}.mmcif"
            filename.symlink_to(cache / f"{pid}.cif")
            rows.append(f"{pid}\t{filename.relative_to(inputs)}\t{i}.5")
        csv.write_text("\n".join(rows))
        data_args = [
            "--data",
            str(csv),
            "--id-col",
            "sample",
            "--target-col",
            "measured",
            "--structure-path-col",
            "file",
        ]
        steps["extract_embeddings"]["max_seq_len"] = 12
        steps["train_head"]["epochs"] = 1
    else:
        steps["fetch"].update(pdb_ids=ids, output_dir=str(cache))
        steps["build_dataset"]["max_seq_len"] = 12
        steps["train"].update(epochs=1, warmup=0)

    run_recipe(recipe, tmp_path, device, data_args)
    if name == "stability_head":
        model = load_model(steps["save"]["model_path"])
        split = json.loads((Path(recipe["checkpoint_dir"]) / "state_after_split.json").read_text())
        held_out = split["indices_test"]
        actual = model.predict(pdb_paths=[cache / f"{ids[i]}.cif" for i in held_out])
        expected = [i + 0.5 for i in held_out]
        metrics = json.loads(
            (Path(recipe["checkpoint_dir"]) / "state_after_eval.json").read_text()
        )["eval_metrics"]
        assert metrics["mae"] == pytest.approx(np.abs(actual - expected).mean(), abs=1e-3)
    else:
        run_dir = Path(recipe["checkpoint_dir"])
        split = json.loads((run_dir / "state_after_split.json").read_text())
        held_out = split["test_paths"] or split["val_paths"]
        eval_dir = tmp_path / "held_out"
        eval_dir.mkdir()
        for filename in held_out:
            (eval_dir / Path(filename).name).symlink_to(filename)
        checkpoint = steps["save"]["checkpoint_dir"]
        result = CliRunner().invoke(
            app,
            [
                "eval",
                checkpoint,
                "--pdbs",
                str(eval_dir),
                "--max-seq-len",
                "12",
                "--device",
                device,
                "--json",
            ],
        )
        assert result.exit_code == 0, (result.output, result.exception)
        scores = json.loads(result.stdout)
        assert scores["n_samples"] == len(held_out)
        assert math.isfinite(scores["structure_loss"])
        if name == "kinase_finetune":
            expected = json.loads((run_dir / "state_after_eval.json").read_text())["eval_metrics"][
                "structure_loss"
            ]
        else:
            expected = torch.load(Path(checkpoint) / "history.pt", weights_only=True)[-1][
                "val_loss"
            ]
        assert scores["structure_loss"] == pytest.approx(expected, abs=1e-5)
