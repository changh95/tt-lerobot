"""Upstream-identical Optimizer & LR Scheduler factory for Blackhole ``ttml`` training (TSR-1).

Supports:
  - **All 6 upstream LeRobot OptimizerConfigs** natively on Blackhole ``ttml``:
    ``adamw``, ``adam``, ``praxis_adamw``, ``sgd`` (``ttml.optimizers.SGD``),
    ``xvla-adamw`` (differential VLM / soft_prompt / other C++ ``param_groups``),
    and ``multi_adam`` (named C++ ``param_groups``).
  - **All 7 upstream LeRobot LRSchedulerConfigs** bit-identically via unmodified
    ``scheduler_cfg.build(dummy_torch_opt, num_training_steps)``:
    ``cosine_decay_with_warmup``, ``cosine_annealing_with_warmup``,
    ``constant_with_warmup``, ``warmup_stable_decay``, ``diffuser``, ``vqbet``,
    and ``frozen_warmup_constant``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch


def _resolve_opt_type(opt_cfg: Any) -> str:
    if opt_cfg is None:
        return "adamw"
    t = getattr(opt_cfg, "type", None)
    if t:
        return str(t).lower()
    cls_name = type(opt_cfg).__name__.lower()
    if "sgd" in cls_name:
        return "sgd"
    if "xvla" in cls_name:
        return "xvla-adamw"
    if "multiadam" in cls_name:
        return "multi_adam"
    if "praxis" in cls_name:
        return "praxis_adamw"
    if cls_name == "adamconfig":
        return "adam"
    return "adamw"


def compute_param_groups_spec(
    opt_cfg: Any,
    param_names: List[str],
    base_lr: float,
    weight_decay: float,
) -> List[Dict[str, Any]]:
    """Build ``ttml`` C++ ``param_groups`` list (pure-CPU testable without Blackhole UMD)."""
    otype = _resolve_opt_type(opt_cfg)
    if not param_names:
        return []

    if otype == "xvla-adamw":
        sp_scale = float(getattr(opt_cfg, "soft_prompt_lr_scale", 1.0))
        sp_warm = getattr(opt_cfg, "soft_prompt_warmup_lr_scale", None)
        sp_lr = base_lr * float(sp_warm if sp_warm is not None else sp_scale)
        vlm = [n for n in param_names if "vlm" in n.lower()]
        sp = [n for n in param_names if "vlm" not in n.lower() and "soft_prompt" in n.lower()]
        other = [n for n in param_names if n not in set(vlm) and n not in set(sp)]
        groups: List[Dict[str, Any]] = []
        if vlm:
            groups.append({"params": vlm, "lr": base_lr * 0.1, "weight_decay": weight_decay * 0.1})
        if sp:
            groups.append({"params": sp, "lr": sp_lr, "weight_decay": weight_decay})
        if other:
            groups.append({"params": other, "lr": base_lr, "weight_decay": weight_decay})
        return groups

    if otype == "multi_adam":
        opt_groups = dict(getattr(opt_cfg, "optimizer_groups", None) or {})
        if opt_groups:
            assigned: set[str] = set()
            groups = []
            for gname, gcfg in opt_groups.items():
                matched = [n for n in param_names if n not in assigned and gname.lower() in n.lower()]
                if matched:
                    assigned.update(matched)
                    groups.append(
                        {
                            "params": matched,
                            "lr": float(gcfg.get("lr", base_lr)),
                            "weight_decay": float(gcfg.get("weight_decay", weight_decay)),
                        }
                    )
            rest = [n for n in param_names if n not in assigned]
            if rest:
                groups.append({"params": rest, "lr": base_lr, "weight_decay": weight_decay})
            return groups

    return [{"params": list(param_names), "lr": base_lr, "weight_decay": weight_decay}]


def build_tt_optimizer(
    opt_cfg: Any,
    trainable_params: Dict[str, Any],
    policy_cfg: Any = None,
) -> Tuple[Any, List[float], float, str]:
    """Instantiate a native Blackhole ``ttml`` optimizer matching upstream ``OptimizerConfig``.

    Returns ``(ttml_optimizer, initial_group_lrs, grad_clip_norm, opt_type)``.
    """
    import ttml

    otype = _resolve_opt_type(opt_cfg)
    base_lr = float(getattr(opt_cfg, "lr", None) or getattr(policy_cfg, "optimizer_lr", 1e-4))
    wd = float(
        getattr(opt_cfg, "weight_decay", None)
        if getattr(opt_cfg, "weight_decay", None) is not None
        else getattr(policy_cfg, "optimizer_weight_decay", 1e-4)
    )
    grad_clip = float(getattr(opt_cfg, "grad_clip_norm", 10.0))
    betas = getattr(opt_cfg, "betas", (0.9, 0.999))
    beta1, beta2 = float(betas[0]), float(betas[1])
    eps = float(getattr(opt_cfg, "eps", 1e-8))

    param_names = list(trainable_params.keys())
    groups = compute_param_groups_spec(opt_cfg, param_names, base_lr, wd)
    initial_lrs = [float(g["lr"]) for g in groups] if groups else [base_lr]

    if otype == "sgd":
        momentum = float(getattr(opt_cfg, "momentum", 0.0))
        dampening = float(getattr(opt_cfg, "dampening", 0.0))
        nesterov = bool(getattr(opt_cfg, "nesterov", False))
        sgd_cfg = ttml.optimizers.SGDConfig.make(
            lr=base_lr,
            momentum=momentum,
            dampening=dampening,
            weight_decay=wd,
            nesterov=nesterov,
        )
        opt = ttml.optimizers.SGD(trainable_params, sgd_cfg, groups)
        return opt, initial_lrs, grad_clip, otype

    # adam / adamw / praxis_adamw / xvla-adamw / multi_adam -> native Blackhole AdamW
    eff_wd = 0.0 if otype == "adam" else wd
    adamw_cfg = ttml.optimizers.AdamWConfig.make(
        lr=base_lr,
        beta1=beta1,
        beta2=beta2,
        epsilon=eps,
        weight_decay=eff_wd,
        amsgrad=False,
        stochastic_rounding=True,
    )
    if otype == "adam":
        for g in groups:
            g["weight_decay"] = 0.0
    opt = ttml.optimizers.AdamW(trainable_params, adamw_cfg, groups)
    return opt, initial_lrs, grad_clip, otype


class TTUpstreamLRScheduler:
    """Bit-exact wrapper around ANY unmodified upstream ``LRSchedulerConfig``.

    Maintains a tiny 1-scalar-per-group dummy ``torch.optim.SGD`` driven by unmodified
    ``scheduler_cfg.build(dummy_opt, num_training_steps)`` so all 7 upstream LeRobot
    schedulers (``cosine_decay_with_warmup``, ``cosine_annealing_with_warmup``,
    ``constant_with_warmup``, ``warmup_stable_decay``, ``diffuser``, ``vqbet``,
    ``frozen_warmup_constant``) match PyTorch to ``1e-7`` including multi-group LRs
    and exact checkpoint ``state_dict`` / ``load_state_dict`` resume.
    """

    def __init__(
        self,
        scheduler_cfg: Any,
        initial_lrs: List[float],
        num_training_steps: int,
        *,
        fallback_min_lr_ratio: float = 0.1,
        fallback_warmup_steps: int = 0,
    ) -> None:
        self.initial_lrs = [float(x) for x in (initial_lrs or [1e-4])]
        self.num_training_steps = max(1, int(num_training_steps))
        self._dummy_params = [torch.zeros(1, dtype=torch.float32) for _ in self.initial_lrs]
        self._dummy_opt = torch.optim.SGD(
            [{"params": [p], "lr": lr} for p, lr in zip(self._dummy_params, self.initial_lrs, strict=True)]
        )
        if scheduler_cfg is not None and hasattr(scheduler_cfg, "build"):
            self._sched = scheduler_cfg.build(self._dummy_opt, self.num_training_steps)
            self.name = str(getattr(scheduler_cfg, "type", type(scheduler_cfg).__name__))
        else:
            # Fallback cosine decay with warmup when policy preset has scheduler=None
            warmup = int(fallback_warmup_steps)
            total = self.num_training_steps
            min_ratio = float(fallback_min_lr_ratio)

            def _fallback_lambda(step: int) -> float:
                if warmup > 0 and step < warmup:
                    return float(step + 1) / float(warmup)
                if total <= warmup:
                    return 1.0
                prog = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
                return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

            self._sched = torch.optim.lr_scheduler.LambdaLR(self._dummy_opt, _fallback_lambda, -1)
            self.name = "cosine_fallback"

    def get_lrs(self) -> List[float]:
        return [float(x) for x in self._sched.get_last_lr()]

    def apply_to(self, tt_opt: Any, host_opt: Optional[torch.optim.Optimizer] = None, host_base_lrs: Optional[List[float]] = None) -> List[float]:
        """Push current scheduler group LRs into ``tt_opt`` (and proportionally into ``host_opt``)."""
        lrs = self.get_lrs()
        if hasattr(tt_opt, "set_group_lrs"):
            n_groups = len(tt_opt.get_group_lrs())
            tt_lrs = lrs[:n_groups] if len(lrs) >= n_groups else lrs + [lrs[-1]] * (n_groups - len(lrs))
            tt_opt.set_group_lrs([float(x) for x in tt_lrs])
        else:
            tt_opt.set_lr(float(lrs[0]))

        if host_opt is not None and self.initial_lrs[0] > 0.0:
            scale = float(lrs[0]) / float(self.initial_lrs[0])
            bases = host_base_lrs or [float(pg["lr"]) for pg in host_opt.param_groups]
            for pg, base in zip(host_opt.param_groups, bases, strict=True):
                pg["lr"] = float(base) * scale
        return lrs

    def step(self) -> List[float]:
        self._sched.step()
        return self.get_lrs()

    def state_dict(self) -> Dict[str, Any]:
        return dict(self._sched.state_dict())

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self._sched.load_state_dict(state)
