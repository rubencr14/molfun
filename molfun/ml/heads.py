"""
Property prediction heads for structure model backbones.

Attaches a lightweight prediction head (MLP, linear, etc.) on top
of frozen or fine-tuned backbone embeddings to predict scalar
or categorical properties (binding affinity, stability, function, …).

This bridges the gap between:
  - **Structure fine-tuning** (FAPE loss on coordinates)
  - **Classical ML** (sklearn on sequence features)

by using learned representations from structure models as input
features for property prediction.

Usage::

    from molfun.ml.heads import PropertyHead

    head = PropertyHead(
        backbone="openfold",
        head_type="mlp",
        task="regression",
        hidden_dims=[256, 128],
    )
    head.fit(pdb_paths, targets)
    preds = head.predict(new_pdb_paths)
"""

from __future__ import annotations

import numpy as np

from molfun.data.datasets.property import PropertyDataset

# ------------------------------------------------------------------
# Embedding extraction (backbone-agnostic)
# ------------------------------------------------------------------


def extract_embeddings(
    pdb_paths: list[str],
    backbone: str = "openfold",
    layer: str = "last",
    pooling: str = "mean",
    device: str = "cpu",
    batch_size: int = 4,
    max_seq_len: int = 256,
) -> np.ndarray:
    """
    Extract per-protein embeddings from a structure model backbone.

    Args:
        pdb_paths: Paths to PDB/CIF files.
        backbone: Model name ("openfold", "protenix", etc.).
        layer: OpenFold exposes the final layer ("last").
        pooling: How to pool residue embeddings ("mean", "max", "cls").
        device: "cpu" or "cuda".
        batch_size: Batch size for inference.

    Returns:
        np.ndarray of shape [N, embedding_dim].
    """
    if backbone == "openfold":
        return _extract_openfold(pdb_paths, layer, pooling, device, batch_size, max_seq_len)
    else:
        raise ValueError(f"Unknown backbone '{backbone}'. Available: 'openfold'")


def _extract_openfold(
    pdb_paths: list[str],
    layer: str,
    pooling: str,
    device: str,
    batch_size: int,
    max_seq_len: int,
) -> np.ndarray:
    """Extract embeddings from OpenFold."""
    import torch

    from molfun.backends.openfold import OpenFoldFeaturizer
    from molfun.helpers.training import to_device
    from molfun.models.structure import MolfunStructureModel

    if layer != "last":
        raise ValueError("OpenFold exposes the final single representation; use layer='last'")
    if pooling not in {"mean", "max", "cls"}:
        raise ValueError(f"Unknown pooling: {pooling!r}")
    if batch_size < 1 or not len(pdb_paths):
        raise ValueError("Provide at least one structure and a positive batch size")
    model = MolfunStructureModel.from_pretrained("openfold", device=device)
    featurizer = OpenFoldFeaturizer(model._config, max_seq_len=max_seq_len)
    from torch.utils.data import DataLoader

    from molfun.data.datasets.structure import StructureDataset, collate_structure_batch

    dataset = StructureDataset(pdb_paths, featurizer=featurizer)
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_structure_batch)
    embeddings = []
    with torch.inference_mode():
        for batch, _ in loader:
            batch = to_device(batch, device)
            single = model.predict(batch).single_repr
            valid = batch["seq_mask"][..., -1].bool()
            for residues, mask in zip(single, valid):
                residues = residues[mask]
                if pooling == "mean":
                    pooled = residues.mean(dim=0)
                elif pooling == "max":
                    pooled = residues.amax(dim=0)
                else:
                    pooled = residues[0]
                embeddings.append(pooled.cpu().float().numpy())
    return np.stack(embeddings)


# ------------------------------------------------------------------
# PropertyHead
# ------------------------------------------------------------------


class PropertyHead:
    """
    Property prediction head on top of structure model embeddings.

    Workflow:
        1. Extract embeddings from a backbone (OpenFold, Protenix, …)
        2. Train a head (MLP, linear, sklearn model) on embeddings → property
        3. Predict on new structures

    Args:
        backbone: Structure model name (e.g. "openfold").
        head_type: Type of prediction head:
            - "mlp":     PyTorch MLP (requires torch).
            - "linear":  Ridge regression (sklearn).
            - "rf":      Random Forest (sklearn).
            - "svm":     SVM (sklearn).
        task: "regression" or "classification".
        hidden_dims: Hidden layer sizes for MLP head (default [256, 128]).
        layer: Backbone layer for embeddings ("last" for OpenFold).
        pooling: Embedding pooling ("mean", "max", "cls").
        device: "cpu" or "cuda".
        **head_params: Extra params passed to the head constructor.
    """

    def __init__(
        self,
        backbone: str = "openfold",
        head_type: str = "mlp",
        task: str = "regression",
        hidden_dims: list[int] | None = None,
        layer: str = "last",
        pooling: str = "mean",
        device: str = "cpu",
        max_seq_len: int = 256,
        **head_params,
    ):
        self.backbone = backbone
        self.head_type = head_type
        self.task = task
        self.hidden_dims = hidden_dims or [256, 128]
        self.layer = layer
        self.pooling = pooling
        self.device = device
        self.max_seq_len = max_seq_len
        self.head_params = head_params

        self._head = None
        self._fitted = False

    def fit(
        self,
        pdb_paths: list[str] | PropertyDataset | None = None,
        y=None,
        embeddings: np.ndarray | None = None,
    ):
        """
        Fit the head on structure embeddings.

        Args:
            pdb_paths: Structure paths or a PropertyDataset with targets.
            y: Target values.
            embeddings: Pre-computed embeddings [N, D].
                        If None, extracted from backbone.

        Returns:
            self
        """
        if isinstance(pdb_paths, PropertyDataset):
            if y is not None:
                raise ValueError("Pass targets in the dataset or as y, not both")
            y = pdb_paths.targets
            pdb_paths = pdb_paths.pdb_paths
        if y is None:
            raise ValueError("Provide y or a PropertyDataset with targets")
        y = np.asarray(y)
        inputs = embeddings if embeddings is not None else pdb_paths
        if inputs is None or not len(inputs):
            raise ValueError("Provide structure paths or embeddings")
        if y.shape not in {(len(inputs),), (len(inputs), 1)}:
            raise ValueError("Provide one target per input")
        y = y.reshape(-1)
        if self.task == "regression":
            y = np.asarray(y, dtype=np.float64)
            if not np.isfinite(y).all():
                raise ValueError("Regression targets must be finite")
        if embeddings is not None:
            embeddings = np.asarray(embeddings)
            if embeddings.ndim != 2 or not embeddings.shape[1] or not np.isfinite(embeddings).all():
                raise ValueError("Provide a finite two-dimensional embedding matrix")
        if embeddings is None:
            embeddings = extract_embeddings(
                pdb_paths,
                backbone=self.backbone,
                layer=self.layer,
                pooling=self.pooling,
                device=self.device,
                max_seq_len=getattr(self, "max_seq_len", 256),
            )

        if self.head_type == "mlp" and self.task == "classification":
            classes, encoded = np.unique(y, return_inverse=True)
            n_classes = self.head_params.get("n_classes", len(classes))
            if n_classes == len(classes):
                self.classes_, y = classes, encoded
            elif np.issubdtype(y.dtype, np.integer) and np.all((y >= 0) & (y < n_classes)):
                self.classes_ = np.arange(n_classes)
            else:
                raise ValueError("n_classes must match the labels or cover their integer indices")
        self._head = self._build_head(embeddings.shape[1])
        self._fit_head(embeddings, y)
        self._fitted = True
        return self

    def predict(
        self,
        pdb_paths: list[str] | None = None,
        embeddings: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Predict properties.

        Args:
            pdb_paths: Paths to PDB/CIF files (ignored if embeddings given).
            embeddings: Pre-computed embeddings [N, D].

        Returns:
            np.ndarray of predictions.
        """
        if not self._fitted:
            raise RuntimeError("Head not fitted yet. Call .fit() first.")

        if embeddings is None:
            if pdb_paths is None:
                raise ValueError("Provide pdb_paths or embeddings")
            embeddings = extract_embeddings(
                pdb_paths,
                backbone=self.backbone,
                layer=self.layer,
                pooling=self.pooling,
                device=self.device,
                max_seq_len=getattr(self, "max_seq_len", 256),
            )

        return self._predict_head(embeddings)

    def _build_head(self, input_dim: int):
        """Construct the head model."""
        if self.head_type == "mlp":
            return self._build_mlp(input_dim)
        elif self.head_type == "linear":
            if self.task == "classification":
                from sklearn.linear_model import LogisticRegression

                return LogisticRegression(**{"max_iter": 1000, **self.head_params})
            else:
                from sklearn.linear_model import Ridge

                return Ridge(**self.head_params)
        elif self.head_type == "rf":
            if self.task == "classification":
                from sklearn.ensemble import RandomForestClassifier

                return RandomForestClassifier(**{"n_estimators": 500, **self.head_params})
            else:
                from sklearn.ensemble import RandomForestRegressor

                return RandomForestRegressor(**{"n_estimators": 500, **self.head_params})
        elif self.head_type == "svm":
            if self.task == "classification":
                from sklearn.svm import SVC

                return SVC(**{"probability": True, **self.head_params})
            else:
                from sklearn.svm import SVR

                return SVR(**self.head_params)
        else:
            raise ValueError(
                f"Unknown head_type '{self.head_type}'. Available: 'mlp', 'linear', 'rf', 'svm'"
            )

    def _build_mlp(self, input_dim: int):
        """Build a PyTorch MLP head."""
        import torch.nn as nn

        layers = []
        prev = input_dim
        for dim in self.hidden_dims:
            layers.extend([nn.Linear(prev, dim), nn.ReLU(), nn.Dropout(0.1)])
            prev = dim
        out_dim = len(self.classes_) if self.task == "classification" else 1
        layers.append(nn.Linear(prev, out_dim))
        return nn.Sequential(*layers)

    def _fit_head(self, X: np.ndarray, y: np.ndarray):
        """Train the head."""
        if self.head_type == "mlp":
            self._fit_mlp(X, y)
        else:
            from sklearn.preprocessing import StandardScaler

            self._scaler = StandardScaler()
            X_scaled = self._scaler.fit_transform(X)
            self._head.fit(X_scaled, y)

    def _fit_mlp(self, X: np.ndarray, y: np.ndarray):
        """Train PyTorch MLP with early stopping."""
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        device = torch.device(self.device)
        self._head = self._head.to(device)

        X_t = torch.tensor(X, dtype=torch.float32)
        if self.task == "classification":
            y_t = torch.tensor(y, dtype=torch.long)
            criterion = nn.CrossEntropyLoss()
        else:
            y_t = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)
            criterion = nn.MSELoss()

        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(
            dataset, batch_size=self.head_params.get("batch_size", 32), shuffle=True
        )

        lr = self.head_params.get("lr", 1e-3)
        epochs = self.head_params.get("epochs", 100)
        optimizer = torch.optim.Adam(self._head.parameters(), lr=lr)

        self._head.train()
        for _epoch in range(epochs):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                out = self._head(xb)
                loss = criterion(out, yb)
                loss.backward()
                optimizer.step()

    def _predict_head(self, X: np.ndarray) -> np.ndarray:
        """Run prediction."""
        if self.head_type == "mlp":
            return self._predict_mlp(X)
        else:
            X_scaled = self._scaler.transform(X)
            return self._head.predict(X_scaled)

    def _predict_mlp(self, X: np.ndarray) -> np.ndarray:
        import torch

        device = torch.device(self.device)
        self._head.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32).to(device)
            out = self._head(X_t).cpu().numpy()
        if self.task == "regression":
            return out.squeeze(-1)
        indices = out.argmax(axis=-1)
        return self.classes_[indices] if hasattr(self, "classes_") else indices

    def describe(self) -> dict:
        return {
            "backbone": self.backbone,
            "head_type": self.head_type,
            "task": self.task,
            "hidden_dims": self.hidden_dims,
            "layer": self.layer,
            "pooling": self.pooling,
            "fitted": self._fitted,
        }

    def save(self, path: str) -> None:
        from molfun.ml.io import save_model

        save_model(self, path)

    @classmethod
    def load(cls, path: str):
        from molfun.ml.io import load_model

        return load_model(path)
