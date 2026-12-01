from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from molfun.cli import app
from molfun.data.datasets import PropertyDataset
from molfun.ml import PropertyHead

RECIPES = Path(__file__).resolve().parents[2] / "recipes"
PDB = "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 20.00           C\nEND\n"


def test_invalid_rows_reported_before_training(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ok.pdb").write_text(PDB)
    table = tmp_path / "labels.csv"
    table.write_text("structure_path,dg\nok.pdb,1.5\nmissing.cif,NaN\nok.pdb,pending\n")
    args = ["run", str(RECIPES / "stability_head.yaml"), "--data", str(table), "--target-col", "dg"]
    for flags in (["--check-data"], ["--device", "cuda"]):
        result = CliRunner().invoke(app, [*args, *flags])
        assert result.exit_code == 1
        for expected in [
            "3 rows, 1 valid, 2 invalid",
            "Row 3",
            "missing.cif",
            "NaN",
            "Row 4",
            "pending",
        ]:
            assert expected in result.output
    assert not (tmp_path / "runs").exists()


def test_structure_directory_and_python_dataset(tmp_path):
    for stem in ("a", "b"):
        (tmp_path / f"{stem}.pdb").write_text(PDB)
    table = tmp_path / "data.csv"
    table.write_text("sample,result\na,1\nb,2\na,3\n")
    result = CliRunner().invoke(
        app,
        [
            "run",
            str(RECIPES / "stability_head.yaml"),
            "--data",
            str(table),
            "--structures",
            str(tmp_path),
            "--id-col",
            "sample",
            "--target-col",
            "result",
            "--check-data",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "3 valid rows · 2 distinct proteins" in result.output
    ds = PropertyDataset.from_csv(
        table, input_kind="structure", pdb_dir=tmp_path, target_col="result", pdb_id_col="sample"
    )
    train, test = ds.split(test_frac=0.5)
    assert set(train.pdb_ids).isdisjoint(test.pdb_ids)
    assert sorted([*train.targets, *test.targets]) == [1, 2, 3]
    assert [ds.to_structure_dataset()[i][1].item() for i in range(3)] == [1, 2, 3]
    features = np.arange(6).reshape(3, 2)
    head = PropertyHead(head_type="linear").fit(ds, embeddings=features)
    direct = PropertyHead(head_type="linear").fit(embeddings=features, y=ds.targets)
    np.testing.assert_array_equal(
        head.predict(embeddings=features), direct.predict(embeddings=features)
    )


def test_custom_sequence_column_and_linked_replicates(tmp_path):
    table = tmp_path / "sequences.tsv"
    table.write_text("prot\taa\ty\na\tacde\t1\nb\tACDE\t2\nB\tCCCC\t3\nc\tDDDD\t4\n")
    result = CliRunner().invoke(
        app,
        [
            "run",
            str(RECIPES / "affinity_rf.yaml"),
            "--data",
            str(table),
            "--id-col",
            "prot",
            "--sequence-col",
            "aa",
            "--target-col",
            "y",
            "--check-data",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "4 valid rows · 2 distinct proteins" in result.output
    ds = PropertyDataset.from_csv(table, sequence_col="aa", pdb_id_col="prot", target_col="y")
    groups = ds.protein_groups()
    assert groups[0] == groups[1] == groups[2] != groups[3]


def test_invalid_schema_and_unsplittable_replicates(tmp_path):
    csv = tmp_path / "labels.csv"
    args = ["run", str(RECIPES / "affinity_rf.yaml"), "--data", str(csv), "--check-data"]
    csv.write_text("seq,kd_nm\nAAAA,1\nAAAA,2\n")
    missing = CliRunner().invoke(app, args)
    assert (
        missing.exit_code and "Missing columns" in missing.output and "sequence" in missing.output
    )
    repeated = CliRunner().invoke(app, [*args, "--sequence-col", "seq"])
    assert repeated.exit_code and "Too few distinct proteins (1)" in repeated.output
