"""
Unified structure model for inference and fine-tuning.

Usage:

    # Inference
    model = MolfunStructureModel("openfold", config=cfg, weights="ckpt.pt")
    output = model.predict(batch)

    # Fine-tuning with strategy
    from molfun.training import LoRAFinetune

    model = MolfunStructureModel(
        "openfold", config=cfg, weights="ckpt.pt",
        head="affinity", head_config={"single_dim": 384},
    )
    strategy = LoRAFinetune(rank=8, lr_lora=1e-4, lr_head=1e-3)
    history = model.fit(train_loader, val_loader, strategy=strategy, epochs=10)
    model.save("checkpoint/")

    # Custom model from pluggable components
    from molfun.modules.builder import ModelBuilder

    built = ModelBuilder(
        embedder="input", block="pairformer", structure_module="ipa",
        n_blocks=8, block_config={"d_single": 256, "d_pair": 128},
    ).build()
    model = MolfunStructureModel.from_custom(built, head="affinity", head_config={"single_dim": 256})

    # Swap modules in a pre-trained model
    model = MolfunStructureModel("openfold", config=cfg, weights="ckpt.pt")
    model.swap("structure_module", MyCustomSM())
"""

from __future__ import annotations

import importlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from molfun.adapters.base import BaseAdapter
from molfun.core.types import SampledStructure, TrunkOutput
from molfun.heads.affinity import AffinityHead
from molfun.heads.generative import GenerativeLossHead
from molfun.heads.structure import StructureLossHead
from molfun.training.peft import MolfunPEFT

if TYPE_CHECKING:
    from molfun.training.base import FinetuneStrategy

logger = logging.getLogger(__name__)

ADAPTER_REGISTRY: dict[str, type[BaseAdapter]] = {}
HEAD_REGISTRY: dict[str, type[nn.Module]] = {
    "affinity": AffinityHead,
    "structure": StructureLossHead,
    "generative": GenerativeLossHead,
}

# Built-in backends as "module:Class", imported lazily so a missing optional
# dependency only disables its own backend.
_BUILTIN_ADAPTERS: dict[str, str] = {
    "openfold": "molfun.backends.openfold.adapter:OpenFoldAdapter",
    "simplefold": "molfun.backends.simplefold.adapter:SimpleFoldAdapter",
}


def _register_adapters():
    """Register every importable built-in backend not already registered.

    Each backend is registered independently: a custom adapter registered
    first, or a backend whose dependencies are missing, never prevents the
    others from being registered.
    """
    for name, target in _BUILTIN_ADAPTERS.items():
        if name in ADAPTER_REGISTRY:
            continue
        module_name, class_name = target.split(":")
        try:
            ADAPTER_REGISTRY[name] = getattr(importlib.import_module(module_name), class_name)
        except ImportError as exc:
            logger.debug("Backend %r unavailable: %s", name, exc)


class MolfunStructureModel:
    """
    Unified API for protein structure models.

    Wraps any registered adapter (OpenFold, ESMFold, ...) with a common
    interface for inference, fine-tuning, task heads, and checkpointing.

    The model itself is agnostic to the training strategy. Strategies
    (HeadOnly, LoRA, Partial, Full) are passed to ``fit()`` and handle
    all freezing, param groups, schedulers, EMA, etc.
    """

    def __init__(
        self,
        name: str,
        model: nn.Module | None = None,
        config: object | None = None,
        weights: str | None = None,
        device: str = "cuda",
        head: str | None = None,
        head_config: dict | None = None,
    ):
        """
        Args:
            name: Model backend ("openfold", "esmfold", ...).
            model: Pre-built nn.Module. If None, built from config.
            config: Backend-specific config object.
            weights: Path to model checkpoint.
            device: Target device.
            head: Task head name ("affinity").
            head_config: Head kwargs (single_dim, hidden_dim, ...).
        """
        _register_adapters()

        self.name = name
        self.device = device

        adapter_cls = ADAPTER_REGISTRY.get(name)
        if adapter_cls is None:
            raise ValueError(f"Unknown model '{name}'. Available: {list(ADAPTER_REGISTRY)}")
        self.adapter: BaseAdapter = adapter_cls(
            model=model,
            config=config,
            weights_path=weights,
            device=device,
        )

        self._peft: MolfunPEFT | None = None
        self._strategy: FinetuneStrategy | None = None

        self._config = config
        self._head_name = head
        self._head_config = dict(head_config or {})
        self.target_unit = None
        self._head_trained = False

        self.head: nn.Module | None = None
        if head:
            self.head = self._build_head(head, head_config or {})

    def _build_head(self, head: str, head_config: dict) -> nn.Module:
        """Resolve head class and inject loss_config for structure heads."""
        head_cls = HEAD_REGISTRY.get(head)
        if head_cls is None:
            raise ValueError(f"Unknown head: {head}. Available: {list(HEAD_REGISTRY)}")
        hcfg = dict(head_config)
        if head == "structure" and "loss_config" not in hcfg:
            hcfg["loss_config"] = self._resolve_loss_config()
        return head_cls(**hcfg).to(self.device)

    def _resolve_loss_config(self):
        """Extract loss config from stored config or adapter model."""
        if self._config is not None and hasattr(self._config, "loss"):
            return self._config.loss
        model_cfg = getattr(self.adapter.model, "config", None)
        if model_cfg is not None and hasattr(model_cfg, "loss"):
            return model_cfg.loss
        raise ValueError(
            "Structure head requires loss_config. Use from_pretrained() "
            "or pass loss_config explicitly in head_config."
        )

    # ------------------------------------------------------------------
    # Pretrained loading
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls,
        name: str = "openfold",
        device: str = "cpu",
        head: str | None = None,
        head_config: dict | None = None,
        cache_dir: str | None = None,
        force_download: bool = False,
    ) -> MolfunStructureModel:
        """
        Load a pretrained model with automatic weight download.

        Downloads weights to ``~/.molfun/weights/<name>/`` on first call,
        then loads from cache on subsequent calls.

        Args:
            name: Pretrained model name. See ``available_pretrained()``.
            device: Target device ("cpu" or "cuda").
            head: Optional task head ("affinity", "structure").
            head_config: Head kwargs.
            cache_dir: Override weight cache directory.
            force_download: Re-download even if cached.

        Returns:
            Ready-to-use MolfunStructureModel.

        Usage::

            model = MolfunStructureModel.from_pretrained("openfold")
            output = model.predict("MKWVTFISLLLLFSSAYS")
        """
        from molfun.hub.registry import PRETRAINED_REGISTRY, download_weights, get_config

        if name not in PRETRAINED_REGISTRY:
            available = ", ".join(sorted(PRETRAINED_REGISTRY.keys()))
            raise ValueError(f"Unknown pretrained model '{name}'. Available: {available}")

        spec = PRETRAINED_REGISTRY[name]
        weights_path = download_weights(
            name,
            force=force_download,
            cache_dir=cache_dir,
        )
        config = get_config(name)

        return cls(
            name=spec.backend,
            config=config,
            weights=str(weights_path),
            device=device,
            head=head,
            head_config=head_config,
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(self, batch_or_sequence, **kwargs) -> TrunkOutput:
        """
        Run inference (no grad, eval mode).

        Accepts either a feature dict (batch) or a raw amino acid sequence
        string. When a string is passed, it is automatically featurized.

        Args:
            batch_or_sequence: Feature dict or amino acid sequence string
                               (e.g. "MKWVTFISLLLLFSSAYS").

        Returns:
            TrunkOutput with single_repr, pair_repr, structure_coords,
            and confidence (pLDDT).

        Usage::

            # From sequence string
            output = model.predict("MKWVTFISLLLLFSSAYS")

            # From pre-built feature dict
            output = model.predict(batch)
        """
        if isinstance(batch_or_sequence, str):
            batch = self._featurize_sequence(batch_or_sequence)
        else:
            batch = batch_or_sequence
        self.adapter.eval()
        return self.adapter(batch)

    def _featurize_sequence(self, sequence: str) -> dict:
        """Convert a raw amino acid sequence to a model-ready feature dict."""
        if self.name == "openfold" or (
            hasattr(self, "adapter") and type(self.adapter).__name__ == "OpenFoldAdapter"
        ):
            return self._featurize_openfold(sequence)
        raise NotImplementedError(
            f"Automatic featurization not implemented for backend '{self.name}'. "
            "Pass a pre-built feature dict instead."
        )

    def _featurize_openfold(self, sequence: str) -> dict:
        """Build a minimal OpenFold feature dict from a sequence string."""
        sequence = sequence.upper().strip()
        L = len(sequence)

        try:
            from openfold.np import residue_constants as rc
        except ImportError:
            raise ImportError(
                "OpenFold is required for sequence featurization. "
                "Install with: pip install molfun[openfold]"
            )

        import torch.nn.functional as F

        aatype = torch.tensor(
            [rc.restype_order.get(aa, rc.restype_num) for aa in sequence],
            dtype=torch.long,
        )
        residue_index = torch.arange(L, dtype=torch.long)
        target_feat = F.one_hot(aatype.clamp(max=21), num_classes=22).float()

        N_msa = 1
        msa = aatype.unsqueeze(0)
        msa_mask = torch.ones(N_msa, L, dtype=torch.float32)
        msa_one_hot = F.one_hot(msa.clamp(max=22), num_classes=23).float()
        msa_feat = torch.zeros(N_msa, L, 49, dtype=torch.float32)
        msa_feat[:, :, :23] = msa_one_hot

        T = 4
        batch = {
            "aatype": aatype,
            "residue_index": residue_index,
            "target_feat": target_feat,
            "seq_length": torch.tensor([L], dtype=torch.int64),
            "seq_mask": torch.ones(L, dtype=torch.float32),
            "msa": msa,
            "msa_mask": msa_mask,
            "msa_feat": msa_feat,
            "deletion_matrix": torch.zeros(N_msa, L, dtype=torch.float32),
            "bert_mask": torch.zeros(N_msa, L, dtype=torch.float32),
            "true_msa": msa.clone(),
            "extra_msa": msa[:1],
            "extra_msa_deletion_value": torch.zeros(1, L, dtype=torch.float32),
            "extra_msa_mask": torch.ones(1, L, dtype=torch.float32),
            "extra_has_deletion": torch.zeros(1, L, dtype=torch.float32),
            "extra_deletion_value": torch.zeros(1, L, dtype=torch.float32),
            "template_aatype": torch.zeros(T, L, dtype=torch.long),
            "template_all_atom_positions": torch.zeros(T, L, 37, 3),
            "template_all_atom_mask": torch.zeros(T, L, 37),
            "template_mask": torch.zeros(T),
            "template_pseudo_beta": torch.zeros(T, L, 3),
            "template_pseudo_beta_mask": torch.zeros(T, L),
            "template_torsion_angles_sin_cos": torch.zeros(T, L, 7, 2),
            "template_alt_torsion_angles_sin_cos": torch.zeros(T, L, 7, 2),
            "template_torsion_angles_mask": torch.zeros(T, L, 7),
            "template_sum_probs": torch.zeros(T, 1),
        }

        # Atom mapping features required by OpenFold's atom14_to_atom37.
        # rc.RESTYPE_ATOM14_TO_ATOM37 and rc.RESTYPE_ATOM37_TO_ATOM14 are
        # prebuilt tables of shape (21, 14) and (21, 37) indexed by aatype.
        aa_idx = aatype.clamp(max=20).long()

        atom14_to_atom37_table = torch.tensor(
            rc.RESTYPE_ATOM14_TO_ATOM37, dtype=torch.long
        )  # (21,14)
        atom37_to_atom14_table = torch.tensor(
            rc.RESTYPE_ATOM37_TO_ATOM14, dtype=torch.long
        )  # (21,37)
        atom14_mask_table = torch.tensor(rc.restype_atom14_mask, dtype=torch.float32)  # (21,14)
        torch.tensor(
            rc.RESTYPE_ATOM14_MASK
            if hasattr(rc, "RESTYPE_ATOM14_MASK")
            else rc.restype_atom14_mask,
            dtype=torch.float32,
        )

        residx_atom14_to_atom37 = atom14_to_atom37_table[aa_idx]  # (L, 14)
        residx_atom37_to_atom14 = atom37_to_atom14_table[aa_idx]  # (L, 37)
        atom14_atom_exists = atom14_mask_table[aa_idx]  # (L, 14)

        # atom37_atom_exists: mark atom37 slots that exist for each residue
        atom37_atom_exists = torch.zeros(L, 37, dtype=torch.float32)
        for i in range(L):
            for j in range(14):
                if atom14_atom_exists[i, j] > 0:
                    a37 = residx_atom14_to_atom37[i, j].item()
                    if a37 >= 0:
                        atom37_atom_exists[i, a37] = 1.0

        batch.update(
            {
                "residx_atom14_to_atom37": residx_atom14_to_atom37,
                "residx_atom37_to_atom14": residx_atom37_to_atom14,
                "atom14_atom_exists": atom14_atom_exists,
                "atom37_atom_exists": atom37_atom_exists,
            }
        )

        skip_recycle = {"seq_length"}
        for k, v in batch.items():
            if k not in skip_recycle and isinstance(v, torch.Tensor):
                batch[k] = v.unsqueeze(-1)

        device = torch.device(self.device)
        batch = {
            k: v.unsqueeze(0).to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

        return batch

    def forward(self, batch: dict, mask: torch.Tensor | None = None) -> dict:
        """
        Full forward: adapter → head.

        Returns dict with "trunk_output" and optionally "preds".
        For StructureLossHead, "preds" is the scalar structure loss.
        """
        trunk_output = self.adapter(batch)
        result = {"trunk_output": trunk_output}
        if self.head is not None:
            result["preds"] = self.head(trunk_output, mask=mask, batch=batch)
        return result

    def sample(self, sequence: str, **kwargs) -> list[SampledStructure]:
        """Sample structures for a sequence with a generative backend.

        Keyword arguments go to the adapter's ``sample`` (e.g. ``num_samples``,
        ``num_steps``, ``seed``).

        Raises:
            NotImplementedError: If the backend is not generative.
        """
        sample = getattr(self.adapter, "sample", None)
        if sample is None:
            raise NotImplementedError(f"backend '{self.name}' does not support sampling")
        return sample(sequence, **kwargs)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        strategy: FinetuneStrategy | None = None,
        epochs: int = 10,
        gradient_checkpointing: bool = False,
        tracker=None,
        checkpoint_dir: str | None = None,
        save_every: int = 0,
        resume_from: str | None = None,
    ) -> list[dict]:
        """
        Fine-tune the model using the given strategy.

        Args:
            train_loader: Training data.
            val_loader: Validation data (optional).
            strategy: FinetuneStrategy instance (HeadOnly, LoRA, Partial, Full).
            epochs: Number of training epochs.
            gradient_checkpointing: Trade compute for VRAM (~40-60% savings).
            tracker: Optional BaseTracker (e.g. ExperimentRegistry) for logging.
            checkpoint_dir: Directory for periodic and best-model checkpoints.
            save_every: Save a checkpoint every N epochs (0 = only best).
            resume_from: Path to checkpoint directory to resume training from.

        Returns:
            List of per-epoch metric dicts.
        """
        if strategy is not None:
            self._strategy = strategy
        if self._strategy is None:
            raise RuntimeError("No strategy provided. Pass e.g. strategy=HeadOnlyFinetune(lr=1e-3)")
        if self.head is None:
            raise RuntimeError("No head configured. Pass head='affinity' or head='structure'.")
        return self._strategy.fit(
            self,
            train_loader,
            val_loader,
            epochs,
            gradient_checkpointing=gradient_checkpointing,
            tracker=tracker,
            checkpoint_dir=checkpoint_dir,
            save_every=save_every,
            resume_from=resume_from,
        )

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Save OpenFold/custom snapshots or compact updates to a pretrained backbone."""
        from tempfile import NamedTemporaryFile

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        head_config = dict(self._head_config)
        if "loss_config" in head_config and hasattr(head_config["loss_config"], "to_dict"):
            head_config["loss_config"] = head_config["loss_config"].to_dict()
        config = self._config.to_dict() if hasattr(self._config, "to_dict") else None
        portable = self.name in {"openfold", "custom"}
        meta = {
            "name": self.name,
            "config": config,
            "portable": portable,
            "builder": getattr(self.adapter, "_config", None) if self.name == "custom" else None,
            "head": self._head_name,
            "head_config": head_config,
            "target_unit": self.target_unit,
            "head_trained": self._head_trained,
        }
        if self._strategy is not None:
            meta["strategy"] = self._strategy.describe()
        if self._peft is not None:
            meta["peft"] = dict(
                method=self._peft.method, config=self._peft.config, use_hf=self._peft.use_hf
            )
            self._peft.save(str(path / "peft_adapter"))
            (path / "peft_config.json").write_text(
                json.dumps(
                    {
                        "method": self._peft.method,
                        "config": self._peft.config,
                        "use_hf": self._peft.use_hf,
                    }
                )
            )
        elif not portable:
            trunk = {
                name: p.detach().cpu()
                for name, p in self.adapter.named_parameters()
                if p.requires_grad
            }
            meta["has_trunk"] = bool(trunk)
            if trunk:
                torch.save(trunk, path / "trunk.pt")
        if self.head is not None:
            torch.save(self.head.state_dict(), path / "head.pt")
        torch.save(meta, path / "meta.pt")
        if not portable:
            (path / "model.pt").unlink(missing_ok=True)
            return
        merged = self._peft is not None and any(
            getattr(m, "_merged", False) or getattr(m, "merged", False)
            for m in self.adapter.modules()
        )
        with NamedTemporaryFile(dir=path, delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            if merged:
                self.unmerge()
            torch.save(
                {
                    "meta": meta,
                    "adapter": self.adapter.state_dict(),
                    "head": self.head.state_dict() if self.head is not None else None,
                },
                tmp_path,
            )
            tmp_path.replace(path / "model.pt")
        finally:
            tmp_path.unlink(missing_ok=True)
            if merged:
                self.merge()

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "cpu") -> MolfunStructureModel:
        """Reconstruct an OpenFold or ModelBuilder model without downloading base weights."""
        model_file = Path(path) / "model.pt"
        if not model_file.is_file():
            raise ValueError(
                "This checkpoint lacks model.pt. For legacy checkpoints construct the original model and call model.load(path)."
            )
        snapshot = torch.load(model_file, map_location="cpu", weights_only=True)
        meta = snapshot["meta"]
        head_config = dict(meta["head_config"])
        if meta["name"] == "openfold" and meta["config"] is not None:
            from ml_collections import ConfigDict

            if "loss_config" in head_config:
                head_config["loss_config"] = ConfigDict(head_config["loss_config"])
            model = cls(
                "openfold",
                config=ConfigDict(meta["config"]),
                device=device,
                head=meta["head"],
                head_config=head_config,
            )
        elif meta["name"] == "custom" and meta["builder"]:
            from molfun.modules.builder import ModelBuilder

            parts = {k: dict(v) for k, v in meta["builder"].items()}
            kwargs = {}
            for key, part in parts.items():
                kwargs[key] = part.pop("name")
                if key == "block":
                    kwargs["n_blocks"] = part.pop("n_blocks")
                kwargs[key + "_config"] = part
            model = cls.from_custom(
                ModelBuilder(**kwargs).build(),
                device=device,
                head=meta["head"],
                head_config=head_config,
            )
        else:
            raise ValueError(
                "This adapter requires its original constructor. Build the model and call model.load(path)."
            )
        model._restore_snapshot(snapshot)
        model.adapter.eval()
        if model.head is not None:
            model.head.eval()
        return model

    def _restore_snapshot(self, snapshot: dict) -> None:
        meta = snapshot["meta"]
        if meta["head"] != self._head_name or meta["name"] != self.name:
            raise ValueError("Checkpoint backend or head does not match the model")
        spec = meta.get("peft")
        if spec and self._peft is None:
            peft = MolfunPEFT(**spec)
            if spec["use_hf"] and not peft.use_hf:
                raise ImportError("Install peft to restore this Hugging Face PEFT checkpoint")
            peft.apply(self.adapter.peft_target_module)
            self._peft = peft
        if self._peft is not None:
            if not spec or (self._peft.config, self._peft.method, self._peft.use_hf) != (
                spec["config"],
                spec["method"],
                spec["use_hf"],
            ):
                raise ValueError("Checkpoint PEFT configuration does not match the model")
            self.unmerge()
        self.adapter.load_state_dict(snapshot["adapter"])
        if self.head is not None:
            self.head.load_state_dict(snapshot["head"])
        self.target_unit = meta.get("target_unit")
        self._head_trained = meta.get("head_trained", False)

    def load(self, path: str) -> None:
        """Restore a full snapshot or apply compact updates to the matching base model."""
        path = Path(path)
        if (path / "model.pt").exists():
            self._restore_snapshot(
                torch.load(path / "model.pt", map_location="cpu", weights_only=True)
            )
            return
        meta = (
            torch.load(path / "meta.pt", map_location="cpu", weights_only=True)
            if (path / "meta.pt").is_file()
            else {}
        )
        compact = meta.get("portable") is False
        has_peft = "peft" in meta if compact else (path / "peft_adapter").exists()
        if has_peft:
            if self._peft is None:
                self._peft = self._peft_from_checkpoint(path)
            self._peft.load(str(path / "peft_adapter"))
        has_trunk = meta.get("has_trunk", False) if compact else (path / "trunk.pt").exists()
        if has_trunk:
            self._load_trunk(torch.load(path / "trunk.pt", map_location="cpu", weights_only=True))
        if self.head is not None and (path / "head.pt").exists():
            self.head.load_state_dict(
                torch.load(path / "head.pt", map_location=self.device, weights_only=True)
            )

        self._head_trained = meta.get("head_trained", False)
        self.target_unit = meta.get("target_unit")

    def _peft_from_checkpoint(self, path: Path) -> MolfunPEFT:
        config_path = path / "peft_config.json"
        if not config_path.is_file():
            raise RuntimeError(
                f"{path} has a PEFT adapter but no peft_config.json; set up the same "
                "PEFT (e.g. LoRAFinetune(...).setup(model)) before load()"
            )
        saved = json.loads(config_path.read_text())
        peft = MolfunPEFT(saved["method"], saved["config"], use_hf=saved["use_hf"])
        peft.apply(self.adapter.peft_target_module)
        return peft

    def _load_trunk(self, trunk: dict[str, torch.Tensor]) -> None:
        params = dict(self.adapter.named_parameters())
        unexpected = sorted(k for k in trunk if k not in params)
        mismatched = sorted(k for k in trunk if k in params and params[k].shape != trunk[k].shape)
        if unexpected or mismatched:
            raise RuntimeError(
                f"trunk.pt does not match this adapter: unexpected={unexpected}, "
                f"shape_mismatch={mismatched}"
            )
        with torch.no_grad():
            for name, value in trunk.items():
                params[name].copy_(value.to(params[name].device))

    # ------------------------------------------------------------------
    # Merge / info
    # ------------------------------------------------------------------

    def merge(self) -> None:
        """Merge PEFT weights into base model for production export."""
        if self._peft is not None:
            self._peft.merge()

    def unmerge(self) -> None:
        if self._peft is not None:
            self._peft.unmerge()

    def summary(self) -> dict:
        info = {"name": self.name, "device": self.device}
        info["adapter"] = self.adapter.param_summary()
        if self._peft is not None:
            info["peft"] = self._peft.summary()
        if self._strategy is not None:
            info["strategy"] = self._strategy.describe()
        if self.head is not None:
            info["head"] = {
                "type": type(self.head).__name__,
                "params": sum(p.numel() for p in self.head.parameters()),
            }
        return info

    # ------------------------------------------------------------------
    # Custom model building
    # ------------------------------------------------------------------

    @classmethod
    def from_custom(
        cls,
        adapter: BaseAdapter,
        device: str = "cuda",
        head: str | None = None,
        head_config: dict | None = None,
    ) -> MolfunStructureModel:
        """
        Create a MolfunStructureModel from a custom adapter (e.g. BuiltModel).

        This bypasses the ADAPTER_REGISTRY and directly uses the provided
        adapter, enabling custom architectures built with ModelBuilder
        or hand-crafted nn.Modules that implement BaseAdapter.

        Usage::

            from molfun.modules.builder import ModelBuilder
            built = ModelBuilder(
                embedder="input", block="pairformer", structure_module="ipa",
            ).build()
            model = MolfunStructureModel.from_custom(
                built, head="affinity", head_config={"single_dim": 256},
            )
        """
        instance = cls.__new__(cls)
        instance.name = "custom"
        instance.device = device
        instance.adapter = adapter.to(device)
        instance._peft = None
        instance._strategy = None
        instance._config = None
        instance._head_name = head
        instance._head_config = dict(head_config or {})
        instance.target_unit = None
        instance._head_trained = False
        instance.head = None
        if head:
            instance.head = instance._build_head(head, head_config or {})
        return instance

    # ------------------------------------------------------------------
    # Module swapping
    # ------------------------------------------------------------------

    def swap(
        self,
        target_path: str,
        new_module: nn.Module,
        transfer_weights: bool = False,
    ) -> nn.Module:
        """
        Replace an internal submodule of the adapter's model.

        Uses ModuleSwapper under the hood. The target_path is relative
        to the adapter's internal model (e.g. "structure_module",
        "evoformer.blocks.0").

        Args:
            target_path: Dotted path to the submodule.
            new_module: Replacement module.
            transfer_weights: Copy matching weights from old module.

        Returns:
            The old (replaced) module.

        Usage::

            from molfun.modules.structure_module import DiffusionStructureModule
            model.swap("structure_module", DiffusionStructureModule(...))
        """
        from molfun.modules.swapper import ModuleSwapper

        target = self.adapter if hasattr(self.adapter, "model") else self.adapter
        actual_model = getattr(target, "model", target)
        return ModuleSwapper.swap(
            actual_model,
            target_path,
            new_module,
            transfer_weights=transfer_weights,
        )

    def swap_all(
        self,
        pattern: str,
        factory,
        transfer_weights: bool = False,
    ) -> int:
        """
        Swap all submodules matching a regex pattern.

        Args:
            pattern: Regex pattern for module names.
            factory: ``factory(name, old_module) → new_module``.
            transfer_weights: Copy matching weights from old modules.

        Returns:
            Number of modules swapped.
        """
        from molfun.modules.swapper import ModuleSwapper

        target = self.adapter if hasattr(self.adapter, "model") else self.adapter
        actual_model = getattr(target, "model", target)
        return ModuleSwapper.swap_all(
            actual_model,
            pattern,
            factory,
            transfer_weights=transfer_weights,
        )

    def discover_modules(self, pattern: str | None = None) -> list[tuple[str, nn.Module]]:
        """List swappable modules inside the model."""
        from molfun.modules.swapper import ModuleSwapper

        target = self.adapter if hasattr(self.adapter, "model") else self.adapter
        actual_model = getattr(target, "model", target)
        return ModuleSwapper.discover(actual_model, pattern=pattern)

    # ------------------------------------------------------------------
    # Hugging Face Hub
    # ------------------------------------------------------------------

    def push_to_hub(
        self,
        repo_id: str,
        token: str | None = None,
        private: bool = False,
        metrics: dict | None = None,
        dataset_name: str | None = None,
        commit_message: str = "Upload Molfun model",
    ) -> str:
        """
        Push model checkpoint + auto-generated model card to HF Hub.

        Args:
            repo_id: Hub repo (e.g. "user/my-affinity-model").
            token: HF API token (or set HF_TOKEN env var).
            private: Whether the repo should be private.
            metrics: Evaluation metrics to include in the model card.
            dataset_name: Training dataset name for the card.
            commit_message: Git commit message for the upload.

        Returns:
            URL of the uploaded repo.

        Usage::

            model.push_to_hub("rubencr/kinase-affinity-lora", metrics={"mae": 0.42})
        """
        import tempfile

        from molfun.tracking.hf_tracker import HuggingFaceTracker
        from molfun.tracking.model_card import generate_model_card

        tracker = HuggingFaceTracker(
            repo_id=repo_id,
            token=token,
            private=private,
        )

        with tempfile.TemporaryDirectory() as tmp:
            self.save(tmp)
            tracker.start_run(name=commit_message, config=self.summary())
            if metrics:
                tracker.log_metrics(metrics)
            tracker.log_artifact(tmp, name="checkpoint")

        card = generate_model_card(
            model_summary=self.summary(),
            metrics=metrics,
            dataset_name=dataset_name,
        )
        tracker.upload_model_card(card)
        tracker.end_run()

        return f"https://huggingface.co/{repo_id}"

    @classmethod
    def from_hub(
        cls,
        repo_id: str,
        token: str | None = None,
        revision: str | None = None,
        device: str = "cpu",
        head: str | None = None,
        head_config: dict | None = None,
    ) -> MolfunStructureModel:
        """
        Download and load a model from Hugging Face Hub.

        Args:
            repo_id: Hub repo (e.g. "user/my-affinity-model").
            token: HF API token.
            revision: Git revision (branch, tag, commit hash).
            device: Target device.
            head: Task head to attach (overrides saved head).
            head_config: Head kwargs (overrides saved config).

        Returns:
            Loaded MolfunStructureModel.

        Usage::

            model = MolfunStructureModel.from_hub("rubencr/kinase-affinity-lora")
            output = model.predict(batch)
        """
        from molfun.tracking.hf_tracker import HuggingFaceTracker

        tracker = HuggingFaceTracker(repo_id=repo_id, token=token)

        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            local_dir = tracker.download_repo(tmp, revision=revision)
            ckpt_dir = Path(local_dir) / "checkpoint"

            if not ckpt_dir.exists():
                ckpt_dir = Path(local_dir)

            if (ckpt_dir / "model.pt").is_file():
                instance = cls.from_checkpoint(str(ckpt_dir), device=device)
                new_head = head or instance._head_name
                config = dict(instance._head_config) if new_head == instance._head_name else {}
                config.update(head_config or {})
                if new_head != instance._head_name or config != instance._head_config:
                    instance.head = instance._build_head(new_head, config).eval()
                    instance._head_name, instance._head_config = new_head, config
                    instance._head_trained = False
                    instance.target_unit = None
                return instance

            meta_path = ckpt_dir / "meta.pt"
            if meta_path.exists():
                meta = torch.load(meta_path, map_location=device, weights_only=True)
                name = meta.get("name", "openfold")
            else:
                name = "custom"

            if name == "custom":
                raise ValueError(
                    "Cannot reconstruct custom models from Hub yet. "
                    "Use from_custom() with a ModelBuilder config instead."
                )

            instance = cls.from_pretrained(
                name=name,
                device=device,
                head=head,
                head_config=head_config,
            )
            instance.load(str(ckpt_dir))

        return instance

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_onnx(
        self,
        path: str,
        seq_len: int = 256,
        opset_version: int = 17,
        simplify: bool = False,
        device: str = "cpu",
    ) -> Path:
        """
        Export model to ONNX format for optimized inference.

        Merge LoRA weights first if applicable::

            model.merge()
            model.export_onnx("model.onnx")

        Args:
            path: Output .onnx file path.
            seq_len: Dummy sequence length for tracing.
            opset_version: ONNX opset version.
            simplify: Run onnx-simplifier after export.
            device: Device for tracing ("cpu" recommended).

        Returns:
            Path to the exported file.
        """
        from molfun.export.onnx import export_onnx

        return export_onnx(
            self,
            path,
            seq_len=seq_len,
            opset_version=opset_version,
            simplify=simplify,
            device=device,
        )

    def export_torchscript(
        self,
        path: str,
        seq_len: int = 256,
        mode: str = "trace",
        optimize: bool = True,
        device: str = "cpu",
    ) -> Path:
        """
        Export model to TorchScript for deployment without Python.

        Merge LoRA weights first if applicable::

            model.merge()
            model.export_torchscript("model.pt")

        Args:
            path: Output .pt file path.
            seq_len: Dummy sequence length for tracing.
            mode: "trace" (default) or "script".
            optimize: Apply inference optimizations.
            device: Device for tracing.

        Returns:
            Path to the exported file.
        """
        from molfun.export.torchscript import export_torchscript

        return export_torchscript(
            self,
            path,
            seq_len=seq_len,
            mode=mode,
            optimize=optimize,
            device=device,
        )

    # ------------------------------------------------------------------
    # Example datasets
    # ------------------------------------------------------------------

    @staticmethod
    def example_dataset(
        name: str = "globins-small",
        cache_dir: str | None = None,
    ) -> list[str]:
        """
        Fetch a small example dataset for quick experimentation.

        Downloads PDB structures to ``~/.molfun/examples/<name>/``
        and returns a list of file paths.

        Available datasets:

        - ``"globins-small"`` — 20 globin structures (small, fast)
        - ``"kinases-small"`` — 30 human kinases
        - ``"gpcr-small"`` — 20 GPCR structures
        - ``"mixed-tiny"`` — 10 mixed structures (fastest)

        Args:
            name: Example dataset name.
            cache_dir: Override cache directory.

        Returns:
            List of paths to downloaded PDB/mmCIF files.

        Usage::

            paths = MolfunStructureModel.example_dataset("globins-small")
            print(f"Downloaded {len(paths)} structures")
        """
        examples = {
            "globins-small": {"collection": "globins", "limit": 20},
            "kinases-small": {"collection": "kinases_human", "limit": 30},
            "gpcr-small": {"collection": "gpcr", "limit": 20},
            "mixed-tiny": {"collection": "globins", "limit": 10},
        }

        if name not in examples:
            available = ", ".join(sorted(examples.keys()))
            raise ValueError(f"Unknown example dataset '{name}'. Available: {available}")

        spec = examples[name]
        base = Path(cache_dir) if cache_dir else Path.home() / ".molfun" / "examples"
        out_dir = base / name
        out_dir.mkdir(parents=True, exist_ok=True)

        existing = list(out_dir.glob("*.cif")) + list(out_dir.glob("*.pdb"))
        if existing:
            return [str(p) for p in sorted(existing)]

        from molfun.data.collections import fetch_collection

        paths = fetch_collection(
            spec["collection"],
            max_structures=spec["limit"],
            cache_dir=str(out_dir),
        )
        return paths

    # ------------------------------------------------------------------
    # Registry queries
    # ------------------------------------------------------------------

    @staticmethod
    def available_models() -> list[str]:
        _register_adapters()
        return list(ADAPTER_REGISTRY.keys())

    @staticmethod
    def available_heads() -> list[str]:
        return list(HEAD_REGISTRY.keys())

    @staticmethod
    def available_pretrained() -> list[str]:
        """List available pretrained model names for from_pretrained()."""
        from molfun.hub.registry import PRETRAINED_REGISTRY

        return list(PRETRAINED_REGISTRY.keys())
