"""
PropertyDataset — unified data wrapper for supervised protein learning.

Lightweight (no torch required) dataset that provides sequences, targets,
and optional PDB paths from multiple sources. Serves as the single data
object that all pipeline steps consume.

Three data typologies, one interface:

1. **Structure fine-tuning** (FAPE): use StructureDataset directly —
   targets are 3D coordinates inside the PDB, no external labels.

2. **Property head** (backbone embeddings + head):
   PropertyDataset provides pdb_paths + targets.
   Embeddings are extracted in a separate step.

3. **Classical ML** (sequence features + sklearn):
   PropertyDataset provides sequences + targets.
   Features are extracted by ProteinFeaturizer.

Usage::

    # From CSV
    ds = PropertyDataset.from_csv("data/affinity.csv",
                                  sequence_col="sequence",
                                  target_col="kd_nm")
    ds.sequences   # ["ACDEF...", ...]
    ds.targets     # np.array([1.2, 3.4, ...])

    # From CSV + PDB directory (for head training)
    ds = PropertyDataset.from_csv("data/labels.csv",
                                  pdb_id_col="pdb_id",
                                  target_col="delta_g",
                                  pdb_dir="data/pdbs/")
    ds.pdb_paths   # [Path("data/pdbs/1abc.cif"), ...]

    # From existing data
    ds = PropertyDataset(sequences=seqs, targets=affinities)

    # From PDB fetch results + CSV labels
    ds = PropertyDataset.from_fetch_and_csv(
        pdb_paths=fetched_paths,
        csv_path="data/labels.csv",
    )
"""

from __future__ import annotations

import csv as _csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_STRUCTURE_SUFFIXES = {".pdb", ".cif", ".mmcif"}


def _index_structures(directory: Path) -> dict[str, list[Path]]:
    files = {}
    if directory.is_dir():
        for path in directory.iterdir():
            if path.suffix.lower() in _STRUCTURE_SUFFIXES and path.is_file():
                files.setdefault(path.stem.casefold(), []).append(path)
    return files


def _find_structure(pid, directory, fmt, index):
    preferred = directory / f"{pid}.{fmt}"
    matches = index.get(pid.casefold(), [])
    if preferred in matches or not matches:
        return preferred
    if len(matches) > 1:
        raise ValueError(f"multiple structures match {pid}; supply an explicit structure path")
    return matches[0]


def _structure_error(path: Path) -> str | None:
    if not path.is_file():
        return f"structure file not found: {path}"
    if path.suffix.lower() not in _STRUCTURE_SUFFIXES:
        return f"expected PDB or mmCIF: {path}"
    from molfun.data.parsers import auto_parser

    try:
        if not auto_parser(str(path)).parse_file(str(path)).sequence:
            return f"no residues found in {path}"
    except Exception as exc:
        return f"cannot read structure {path}: {exc}"
    return None


@dataclass
class PropertyDataset:
    """
    Unified data container for supervised protein property prediction.

    Attributes:
        sequences:  Protein sequences (str). Required for classical ML.
        targets:    Target values (np.ndarray). Required for supervised learning.
        pdb_ids:    PDB identifiers (optional, for linking structures to labels).
        pdb_paths:  Paths to PDB/CIF files (optional, for head training).
        labels:     Human-readable target column name.
        metadata:   Extra per-sample metadata dicts.
    """

    sequences: list[str] = field(default_factory=list)
    targets: np.ndarray | None = None
    pdb_ids: list[str] = field(default_factory=list)
    pdb_paths: list[Path] = field(default_factory=list)
    target_name: str = "target"
    metadata: list[dict] = field(default_factory=list)

    def __len__(self) -> int:
        if self.targets is not None:
            return len(self.targets)
        if self.sequences:
            return len(self.sequences)
        if self.pdb_paths:
            return len(self.pdb_paths)
        return 0

    def __repr__(self) -> str:
        parts = [f"PropertyDataset(n={len(self)}"]
        if self.sequences:
            parts.append(f"sequences={len(self.sequences)}")
        if self.targets is not None:
            parts.append(f"targets={len(self.targets)}")
        if self.pdb_paths:
            parts.append(f"pdb_paths={len(self.pdb_paths)}")
        if self.target_name != "target":
            parts.append(f"target='{self.target_name}'")
        return ", ".join(parts) + ")"

    @property
    def has_sequences(self) -> bool:
        return bool(self.sequences)

    @property
    def has_targets(self) -> bool:
        return self.targets is not None and len(self.targets) > 0

    @property
    def has_structures(self) -> bool:
        return bool(self.pdb_paths)

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
        sequence_col: str = "sequence",
        target_col: str = "target",
        pdb_id_col: str = "pdb_id",
        sep: str | None = None,
        pdb_dir: str | Path | None = None,
        pdb_fmt: str = "cif",
        categorical: bool = False,
        structure_path_col: str = "structure_path",
        input_kind: str | None = None,
        required_columns: tuple[str, ...] = (),
    ) -> PropertyDataset:
        """Load CSV/TSV. Set input_kind to 'sequence' or 'structure' to validate supervised inputs.

        Paths in structure_path_col are relative to the table. Otherwise structures
        are located under pdb_dir using the PDB ID and pdb_fmt. Without input_kind,
        missing optional columns are allowed, including for unlabeled inference.
        """
        path = Path(csv_path)
        if input_kind not in (None, "sequence", "structure"):
            raise ValueError(f"Unknown input_kind: {input_kind}")
        ds = cls()
        targets = []
        problems = []
        total = 0
        checked_paths = {}
        directory = Path(pdb_dir) if pdb_dir else None
        index = _index_structures(directory) if directory and input_kind == "structure" else {}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            if sep is None:
                sep = "\t" if "\t" in stream.readline() else ","
                stream.seek(0)
            reader = _csv.DictReader(stream, delimiter=sep)
            fields = reader.fieldnames or []
            if not fields:
                raise ValueError(f"Empty CSV file: {path}")
            if len(fields) != len(set(fields)):
                raise ValueError(f"Duplicate column names in {path}: {fields}")
            required = list(required_columns)
            if input_kind:
                required.append(target_col)
            if input_kind == "sequence":
                required.append(sequence_col)
            missing = [key for key in dict.fromkeys(required) if key not in fields]
            if missing:
                raise ValueError(f"Missing columns {missing} in {path}. Available: {fields}")
            if input_kind == "structure" and structure_path_col not in fields:
                if pdb_id_col not in fields or pdb_dir is None:
                    raise ValueError(
                        f"Provide '{structure_path_col}' or '{pdb_id_col}' and --structures"
                    )
            for row in reader:
                total += 1
                errors = []
                if None in row:
                    errors.append("too many fields")
                seq = (row.get(sequence_col) or "").strip().upper()
                pid = (row.get(pdb_id_col) or "").strip()
                if input_kind == "sequence" and (not seq or not seq.isascii() or not seq.isalpha()):
                    errors.append(f"{sequence_col}: expected a protein sequence")
                if target_col in fields:
                    label = (row.get(target_col) or "").strip()
                    try:
                        value = label if categorical else float(label)
                        if not label or (not categorical and not np.isfinite(value)):
                            raise ValueError
                        targets.append(value)
                    except ValueError:
                        expected = "a class label" if categorical else "a finite number"
                        errors.append(f"{target_col}: expected {expected}, got {label!r}")
                if sequence_col in fields:
                    ds.sequences.append(seq)
                if pdb_id_col in fields:
                    ds.pdb_ids.append(pid)
                location = (row.get(structure_path_col) or "").strip()
                structure = None
                if location:
                    structure = path.absolute().parent / location
                elif pid and directory:
                    try:
                        structure = _find_structure(pid, directory, pdb_fmt, index)
                    except ValueError as exc:
                        errors.append(str(exc))
                elif input_kind == "structure" or structure_path_col in fields:
                    errors.append(f"missing structure path or {pdb_id_col}")
                if structure is not None:
                    ds.pdb_paths.append(structure)
                    if input_kind == "structure":
                        if structure not in checked_paths:
                            checked_paths[structure] = _structure_error(structure)
                        if checked_paths[structure]:
                            errors.append(checked_paths[structure])
                extra = {
                    k: v
                    for k, v in row.items()
                    if k not in (sequence_col, target_col, pdb_id_col, structure_path_col)
                }
                if extra:
                    ds.metadata.append(extra)
                if errors:
                    problems.append(f"Row {reader.line_num}: " + "; ".join(errors))
        if not total:
            raise ValueError(f"Empty CSV file: {path}")
        if problems:
            invalid = len(problems)
            raise ValueError(
                f"{path}: {total} rows, {total - invalid} valid, {invalid} invalid\n"
                + "\n".join(problems)
            )
        if targets:
            ds.targets = np.asarray(targets)
            ds.target_name = target_col
        return ds

    @classmethod
    def from_fetch_and_csv(
        cls,
        pdb_paths: list[str | Path],
        csv_path: str | Path,
        target_col: str = "target",
        pdb_id_col: str = "pdb_id",
        sep: str | None = None,
    ) -> PropertyDataset:
        """
        Combine PDB paths from a fetch step with labels from a CSV.

        Matches PDB file stems to the pdb_id column. Only structures
        that have a matching label are kept.
        """
        csv_ds = cls.from_csv(csv_path, target_col=target_col, pdb_id_col=pdb_id_col, sep=sep)
        if not csv_ds.has_targets:
            raise ValueError(f"CSV has no '{target_col}' column")

        labels = {}
        for pid, target in zip(csv_ds.pdb_ids, csv_ds.targets):
            labels.setdefault(pid.upper(), []).append(target)
        matched_paths = []
        matched_ids = []
        matched_targets = []
        for filename in pdb_paths:
            path = Path(filename)
            pid = path.stem.split(".")[0].upper()
            for value in labels.get(pid, []):
                matched_paths.append(path)
                matched_ids.append(pid)
                matched_targets.append(value)

        return cls(
            pdb_paths=matched_paths,
            pdb_ids=matched_ids,
            targets=np.array(matched_targets, dtype=np.float64) if matched_targets else None,
            target_name=target_col,
        )

    @classmethod
    def from_inline(
        cls,
        sequences: list[str] | None = None,
        targets: list[float] | None = None,
        pdb_paths: list[str | Path] | None = None,
        target_name: str = "target",
    ) -> PropertyDataset:
        """Create dataset from in-memory data."""
        return cls(
            sequences=sequences or [],
            targets=np.array(targets, dtype=np.float64) if targets else None,
            pdb_paths=[Path(p) for p in pdb_paths] if pdb_paths else [],
            target_name=target_name,
        )

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def extract_sequences(self) -> list[str]:
        """
        Extract sequences from PDB files if not already present.

        Requires pdb_paths to be set and molfun parsers to be available.
        """
        if self.sequences:
            return self.sequences

        if not self.pdb_paths:
            raise ValueError("No sequences or pdb_paths to extract from")

        from molfun.data.parsers import auto_parser

        sequences = []
        for p in self.pdb_paths:
            parser = auto_parser(str(p))
            parsed = parser.parse_file(str(p))
            sequences.append(parsed.sequence)
        self.sequences = sequences
        return sequences

    def split(
        self,
        test_frac: float = 0.2,
        seed: int = 42,
    ) -> tuple[PropertyDataset, PropertyDataset]:
        """
        Random train/test split. Returns two new PropertyDataset instances.
        """
        train, test = self.split_indices(test_frac, seed)
        return self._subset(train), self._subset(test)

    def protein_groups(self) -> list[int]:
        """Rows sharing an ID, sequence, or resolved file belong to one group."""
        parents = list(range(len(self)))

        def root(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i

        for values in (self.pdb_ids, self.sequences, self.pdb_paths):
            if not len(values):
                continue
            if len(values) != len(self):
                raise ValueError("Provide one protein identifier per row")
            seen = {}
            for i, value in enumerate(values):
                if value:
                    key = (
                        Path(value).resolve()
                        if values is self.pdb_paths
                        else str(value).strip().upper()
                    )
                    parents[root(i)] = root(seen.setdefault(key, i))
        return [root(i) for i in range(len(self))]

    def split_indices(self, test_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Randomly split distinct proteins, keeping all their measurements together."""
        groups = np.asarray(self.protein_groups())
        unique = np.unique(groups)
        if not 0 < test_frac < 1:
            raise ValueError("The test fraction must be between zero and one")
        n_test = int(np.ceil(len(unique) * test_frac))
        if not 0 < n_test < len(unique):
            raise ValueError(f"Too few distinct proteins ({len(unique)}) for this split")
        shuffled = np.random.RandomState(seed).permutation(unique)
        test_mask = np.isin(groups, shuffled[:n_test])
        return np.flatnonzero(~test_mask), np.flatnonzero(test_mask)

    def _subset(self, indices) -> PropertyDataset:
        return PropertyDataset(
            sequences=[self.sequences[i] for i in indices] if self.sequences else [],
            targets=self.targets[indices] if self.targets is not None else None,
            pdb_ids=[self.pdb_ids[i] for i in indices] if self.pdb_ids else [],
            pdb_paths=[self.pdb_paths[i] for i in indices] if self.pdb_paths else [],
            target_name=self.target_name,
            metadata=[self.metadata[i] for i in indices] if self.metadata else [],
        )

    def to_structure_dataset(self, **kwargs):
        """
        Convert to a torch StructureDataset for DL fine-tuning.

        Requires torch and pdb_paths.
        """
        from molfun.data.datasets.structure import StructureDataset

        if not self.pdb_paths:
            raise ValueError("Cannot convert to StructureDataset without pdb_paths")

        labels = self.targets.tolist() if self.has_targets else None
        return StructureDataset(
            pdb_paths=[str(p) for p in self.pdb_paths],
            labels=labels,
            **kwargs,
        )

    def to_affinity_dataset(self, **kwargs):
        """
        Convert to a torch AffinityDataset for DL affinity prediction.

        Requires torch, pdb_paths, and a pdb_dir.
        """
        from molfun.data.datasets.affinity import AffinityDataset
        from molfun.data.sources.affinity import AffinityRecord

        if self.pdb_paths and self.has_targets:
            kwargs.pop("fmt", None)  # Paths already specify the format.
            return AffinityDataset(self.to_structure_dataset(**kwargs))

        if not self.pdb_ids or not self.has_targets:
            raise ValueError("Need pdb_ids and targets for AffinityDataset")

        records = [
            AffinityRecord(pdb_id=pid, affinity=float(t))
            for pid, t in zip(self.pdb_ids, self.targets)
        ]
        pdb_dir = self.pdb_paths[0].parent if self.pdb_paths else Path(".")
        return AffinityDataset.from_records(records, pdb_dir=pdb_dir, **kwargs)

    def to_dict(self) -> dict:
        """Export as a dict suitable for pipeline state."""
        d: dict = {}
        if self.sequences:
            d["sequences"] = self.sequences
        if self.targets is not None:
            d["y"] = self.targets
        if self.pdb_ids:
            d["pdb_ids"] = self.pdb_ids
        if self.pdb_paths:
            d["pdb_paths"] = [str(p) for p in self.pdb_paths]
        d["target_name"] = self.target_name
        return d
