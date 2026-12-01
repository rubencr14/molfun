"""
LoRA fine-tuning: frozen trunk + low-rank adaptation + task head.

Inherits from HeadOnlyFinetune because the trunk is still frozen —
we just add trainable LoRA parameters on top.
"""

from __future__ import annotations

from molfun.training.head_only import HeadOnlyFinetune
from molfun.training.peft import MolfunPEFT


class LoRAFinetune(HeadOnlyFinetune):
    """
    Freeze trunk, inject LoRA into attention layers, train LoRA + head.

    When ``target_modules`` is None, the adapter's ``default_peft_targets``
    is used — each adapter knows the naming convention of its own attention
    projections (OpenFold: ``linear_q/linear_v``, Protenix: ``q_proj/v_proj``,
    etc.). This makes LoRA work out of the box with any registered adapter.

    Usage::

        strategy = LoRAFinetune(
            rank=8, alpha=16.0,
            lr_head=1e-3, lr_lora=1e-4,
            warmup_steps=200, ema_decay=0.999,
            accumulation_steps=4,
        )
        history = strategy.fit(model, train_loader, val_loader, epochs=10)

        # Export merged weights
        model.merge()
    """

    def __init__(
        self,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        target_modules: list[str] | None = None,
        use_hf: bool = True,
        lr_head: float | None = None,
        lr_lora: float | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.rank = rank
        self.alpha = alpha
        self.dropout = dropout
        self._target_modules_override = target_modules
        self.use_hf = use_hf
        self.lr_head = lr_head or self.lr
        self.lr_lora = lr_lora or self.lr

    def _resolve_target_modules(self, model) -> list[str]:
        """Resolve target modules: explicit override > adapter defaults > fallback."""
        if self._target_modules_override is not None:
            return self._target_modules_override

        defaults = model.adapter.default_peft_targets
        if defaults:
            return defaults

        return ["linear_q", "linear_v"]

    def _setup_impl(self, model) -> None:
        target_modules = self._resolve_target_modules(model)

        peft = MolfunPEFT.lora(
            rank=self.rank,
            alpha=self.alpha,
            dropout=self.dropout,
            target_modules=target_modules,
            use_hf=self.use_hf,
        )
        if model._peft is not None:
            current = model._peft
            if (current.method, current.config, current.use_hf) != (
                peft.method,
                peft.config,
                peft.use_hf,
            ):
                raise ValueError("The requested LoRA strategy differs from the restored adapter")
            params = current.trainable_parameters()
            super()._setup_impl(model)
            for param in params:
                param.requires_grad_(True)
            return
        super()._setup_impl(model)
        peft.apply(model.adapter.peft_target_module)
        model._peft = peft

    @property
    def target_modules(self) -> list[str] | None:
        return self._target_modules_override

    def param_groups(self, model) -> list[dict]:
        if model.head is None:
            raise RuntimeError("No head attached to model.")
        if model._peft is None:
            raise RuntimeError("PEFT not configured — setup() was not called.")
        groups = []
        head_params = list(model.head.parameters())
        if head_params:
            groups.append({"params": head_params, "lr": self.lr_head})
        groups.append({"params": model._peft.trainable_parameters(), "lr": self.lr_lora})
        return groups

    def describe(self) -> dict:
        d = super().describe()
        d.update(
            {
                "rank": self.rank,
                "alpha": self.alpha,
                "target_modules": self._target_modules_override,
                "lr_head": self.lr_head,
                "lr_lora": self.lr_lora,
            }
        )
        return d
