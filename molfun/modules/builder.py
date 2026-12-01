"""
Model builder: compose custom models from pluggable components.

ModelBuilder provides a declarative way to assemble a protein structure
prediction model from individual components (embedder, blocks, structure
module), creating a unified nn.Module that conforms to the BaseAdapter
interface so it can be used with MolfunStructureModel.

Usage
-----
    from molfun.modules.builder import ModelBuilder

    # AF3-style Pairformer model
    model = ModelBuilder(
        embedder="input",
        embedder_config={"d_single": 256, "d_pair": 128},
        block="pairformer",
        block_config={"d_single": 256, "d_pair": 128, "attention_cls": "flash"},
        n_blocks=24,
        structure_module="ipa",
        structure_module_config={"d_single": 256, "d_pair": 128},
    ).build()

    # ESMFold-style model
    model = ModelBuilder(
        embedder="esm",
        embedder_config={"esm_model": "esm2_t33_650M_UR50D", "d_single": 384, "d_pair": 0},
        block="simple_transformer",
        block_config={"d_single": 384, "attention_cls": "flash"},
        n_blocks=8,
        structure_module="ipa",
        structure_module_config={"d_single": 384, "d_pair": 128},
    ).build()

    # Use with Molfun's training framework
    molfun_model = MolfunStructureModel.from_custom(model, head="affinity", ...)
"""

from __future__ import annotations

import torch.nn as nn

from molfun.adapters.base import BaseAdapter
from molfun.core.types import TrunkOutput
from molfun.modules.blocks.base import BLOCK_REGISTRY
from molfun.modules.embedders.base import EMBEDDER_REGISTRY, BaseEmbedder
from molfun.modules.structure_module.base import (
    STRUCTURE_MODULE_REGISTRY,
    BaseStructureModule,
)


class ModelBuilder:
    """
    Declarative builder for custom protein models.

    Resolves component names from registries and wires them together
    into a ``BuiltModel`` (which is a ``BaseAdapter``).
    """

    def __init__(
        self,
        embedder: str = "input",
        embedder_config: dict | None = None,
        block: str = "pairformer",
        block_config: dict | None = None,
        n_blocks: int = 8,
        structure_module: str = "ipa",
        structure_module_config: dict | None = None,
    ):
        self.embedder_name = embedder
        self.embedder_config = embedder_config or {}
        self.block_name = block
        self.block_config = block_config or {}
        self.n_blocks = n_blocks
        self.sm_name = structure_module
        self.sm_config = structure_module_config or {}

    def build(self) -> BuiltModel:
        """Assemble and return the model."""
        embedder_config = dict(self.embedder_config)
        block_config = dict(self.block_config)
        sm_config = dict(self.sm_config)
        block_dim = "d_msa" if self.block_name == "evoformer" else "d_single"
        if self.embedder_name in {"input", "esm"}:
            if block_dim in block_config:
                embedder_config.setdefault("d_single", block_config[block_dim])
            if "d_pair" in block_config:
                embedder_config.setdefault("d_pair", block_config["d_pair"])
            if self.embedder_name == "input" and "d_single" in embedder_config:
                embedder_config.setdefault("d_msa", embedder_config["d_single"])
        embedder = EMBEDDER_REGISTRY.build(self.embedder_name, **embedder_config)
        single_dim = embedder_config.get("d_msa", embedder.d_single)
        if self.block_name in {"evoformer", "pairformer", "simple_transformer"}:
            block_config.setdefault(block_dim, single_dim)
            if self.block_name != "simple_transformer":
                block_config.setdefault("d_pair", embedder.d_pair)
        blocks = nn.ModuleList(
            BLOCK_REGISTRY.build(self.block_name, **block_config) for _ in range(self.n_blocks)
        )
        if blocks and (
            blocks[0].d_single != single_dim or blocks[0].d_pair not in (0, embedder.d_pair)
        ):
            raise ValueError("Incompatible single or pair dimensions between embedder and block")
        if self.sm_name in {"ipa", "diffusion"}:
            sm_config.setdefault("d_single", single_dim)
            if embedder.d_pair:
                sm_config.setdefault("d_pair", embedder.d_pair)
        sm = STRUCTURE_MODULE_REGISTRY.build(self.sm_name, **sm_config)
        if embedder.d_pair and (sm.d_single != single_dim or sm.d_pair != embedder.d_pair):
            raise ValueError("Incompatible single or pair dimensions for the structure module")

        return BuiltModel(
            embedder=embedder,
            blocks=blocks,
            structure_module=sm,
            config=self._config_dict(),
        )

    def _config_dict(self) -> dict:
        return {
            "embedder": {"name": self.embedder_name, **self.embedder_config},
            "block": {"name": self.block_name, "n_blocks": self.n_blocks, **self.block_config},
            "structure_module": {"name": self.sm_name, **self.sm_config},
        }


class BuiltModel(BaseAdapter):
    """
    A model assembled from pluggable components.

    Implements ``BaseAdapter`` so it can be wrapped by ``MolfunStructureModel``
    and used with all existing training strategies, heads, and losses.
    """

    def __init__(
        self,
        embedder: BaseEmbedder,
        blocks: nn.ModuleList,
        structure_module: BaseStructureModule,
        config: dict | None = None,
    ):
        super().__init__()
        self.embedder = embedder
        self.blocks = blocks
        self.structure_module = structure_module
        self._config = config or {}

    def forward(self, batch: dict) -> TrunkOutput:
        aatype = batch.get("aatype")
        residue_index = batch.get("residue_index")
        msa = batch.get("msa")
        msa_mask = batch.get("msa_mask")

        # Strip recycling dim if present
        if aatype is not None and aatype.dim() > 2:
            aatype = aatype[..., 0] if aatype.shape[-1] == 1 else aatype
        if residue_index is not None and residue_index.dim() > 2:
            residue_index = residue_index[..., 0] if residue_index.shape[-1] == 1 else residue_index

        emb_out = self.embedder(
            aatype=aatype,
            residue_index=residue_index,
            msa=msa,
            msa_mask=msa_mask,
        )

        single = emb_out.single
        pair = emb_out.pair

        use_msa = self._config.get("block", {}).get("name") == "evoformer"
        for block in self.blocks:
            inp = single
            if use_msa and single.dim() == 3:
                inp = single.unsqueeze(1)
            elif not use_msa and single.dim() == 4:
                inp = single[:, 0]
            out = block(inp, pair=pair)
            single = out.single
            if out.pair is not None:
                pair = out.pair

        # Extract first row if still MSA-shaped [B, N, L, D]
        if single.dim() == 4:
            single_repr = single[:, 0]
        else:
            single_repr = single

        sm_out = None
        structure_coords = None
        confidence = None

        if pair is not None:
            sm_kwargs = {"aatype": aatype}
            gt = batch.get("all_atom_positions", batch.get("gt_coords"))
            if gt is not None:
                sm_kwargs["gt_coords"] = gt
            sm_out = self.structure_module(
                single_repr,
                pair,
                **sm_kwargs,
            )
            structure_coords = sm_out.positions
            confidence = sm_out.confidence

        return TrunkOutput(
            single_repr=single_repr,
            pair_repr=pair,
            structure_coords=structure_coords,
            confidence=confidence,
            extra={"sm_output": sm_out, "_config": self._config},
        )

    def freeze_trunk(self) -> None:
        for p in self.parameters():
            p.requires_grad = False

    def unfreeze_trunk(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    @property
    def peft_target_module(self) -> nn.Module:
        return self.blocks

    def get_trunk_blocks(self) -> nn.ModuleList:
        return self.blocks

    def get_structure_module(self):
        return self.structure_module

    def get_input_embedder(self):
        return self.embedder

    @property
    def default_peft_targets(self) -> list[str]:
        return ["q_proj", "v_proj"]

    def param_summary(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}

    def summary(self) -> dict:
        return {
            "config": self._config,
            "n_blocks": len(self.blocks),
            "embedder": type(self.embedder).__name__,
            "structure_module": type(self.structure_module).__name__,
            **self.param_summary(),
        }
