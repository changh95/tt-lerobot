"""Pluggable adapter wiring external ``changh95/tt-pi-0.5`` (53 ms megakernel) into LeRobot.

Allows ``tt-lerobot-policy-server`` (Zenoh + ``PolicyRunner`` + ``RTC``) and
``tt-lerobot-eval`` to run either:
  - ``engine="ttml"`` (default): built-in Blackhole ``ttnn`` SigLIP-SO400M + ``ttml``
    18-layer PaliGemma-2B KV-cache + Gemma-300M AdaRMS Euler denoiser (`~255 ms`).
  - ``engine="megakernel"``: external ``changh95/tt-pi-0.5`` (`~53 ms` Blackhole TTNN
    megakernel) dropped straight into unmodified LeRobot ``PI05Policy.model.sample_actions``.

How to plug in an external megakernel implementation:
  1. Set ``TT_PI05_BACKEND="module.path:ClassOrFactory"`` (or pass ``backend_spec=...`` /
     ``backend=instance``). If unset, probes ``tt_pi05``, ``tt_pi_0_5``, and ``pi05_ttnn``.
  2. The backend object may implement any one of:
       - ``sample_actions(images, img_masks, tokens, masks, *, states=None, state_masks=None,
         noise=None, num_steps=None, hard_prefix=None, hard_prefix_mask=None, **kwargs)``
       - ``predict_action_chunk(images=..., img_masks=..., tokens=..., masks=..., ...)``
       - ``__call__(images, img_masks, tokens, masks, ...)``
  3. If ``RTC mode="trained"`` is requested on a megakernel that does not advertise
     ``supports_rtc_trained = True``, the adapter can optionally fall back to the built-in
     ``TTPI05InferenceEngine`` (when ``fallback_engine`` is provided) or raise clearly.
"""

from __future__ import annotations

import importlib
import inspect
import os
from typing import Any, Optional, Protocol, runtime_checkable

import numpy as np
import torch


@runtime_checkable
class PI05MegakernelBackend(Protocol):
    """Minimal contract satisfied by an external ``changh95/tt-pi-0.5`` engine."""

    def sample_actions(
        self,
        images: list[torch.Tensor],
        img_masks: list[torch.Tensor],
        tokens: torch.Tensor,
        masks: torch.Tensor,
        *,
        states: Optional[torch.Tensor] = None,
        state_masks: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        hard_prefix: Optional[torch.Tensor] = None,
        hard_prefix_mask: Optional[torch.Tensor] = None,
        inference_delay: Optional[int] = None,
        prev_chunk_left_over: Optional[torch.Tensor] = None,
        execution_horizon: Optional[int] = None,
    ) -> torch.Tensor | np.ndarray: ...


_DEFAULT_CANDIDATE_SPECS = (
    "tt_pi05:PI05MegakernelEngine",
    "tt_pi05.engine:PI05MegakernelEngine",
    "tt_pi_0_5:PI05MegakernelEngine",
    "pi05_ttnn:PI05MegakernelEngine",
)


def _instantiate_backend(factory: Any, pt_policy: Any, checkpoint_path: Optional[str], mesh_device: Any) -> Any:
    """Instantiate a backend class or factory passing only the kwargs its signature accepts."""
    if not callable(factory):
        return factory
    sig = inspect.signature(factory)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    candidate_kwargs = {
        "policy": pt_policy,
        "pt_policy": pt_policy,
        "config": pt_policy.config,
        "checkpoint_path": checkpoint_path or getattr(pt_policy.config, "pretrained_path", None),
        "pretrained_path": checkpoint_path or getattr(pt_policy.config, "pretrained_path", None),
        "mesh_device": mesh_device,
        "device": mesh_device,
    }
    if accepts_var_kw:
        return factory(**candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
    return factory(**filtered)


def resolve_pi05_megakernel_backend(
    pt_policy: Any,
    *,
    backend: Any = None,
    backend_spec: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    mesh_device: Any = None,
) -> Any:
    """Resolve and instantiate an external ``changh95/tt-pi-0.5`` megakernel backend."""
    if backend is not None:
        return _instantiate_backend(backend, pt_policy, checkpoint_path, mesh_device)

    spec = backend_spec or os.environ.get("TT_PI05_BACKEND")
    specs = (spec,) if spec else _DEFAULT_CANDIDATE_SPECS

    errors: list[str] = []
    for entry in specs:
        if ":" not in entry:
            errors.append(f"Invalid backend spec {entry!r} (expected 'module.path:Attr')")
            continue
        mod_name, attr_name = entry.split(":", 1)
        try:
            mod = importlib.import_module(mod_name)
            factory = getattr(mod, attr_name)
            return _instantiate_backend(factory, pt_policy, checkpoint_path, mesh_device)
        except Exception as exc:
            errors.append(f"{entry}: {type(exc).__name__}: {exc}")

    raise ImportError(
        "Could not locate an installed external changh95/tt-pi-0.5 megakernel backend.\n"
        "Install changh95/tt-pi-0.5 into this venv and/or set TT_PI05_BACKEND='pkg.mod:EngineClass'.\n"
        "Tried:\n  - " + "\n  - ".join(errors)
    )


class TTPI05MegakernelAdapter:
    """Drop-in ``PI05Pytorch.sample_actions`` adapter wrapping an external ``tt-pi-0.5`` megakernel."""

    def __init__(
        self,
        pt_policy: Any,
        *,
        backend: Any = None,
        backend_spec: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        mesh_device: Any = None,
        fallback_engine: Any = None,
    ) -> None:
        self.pt_policy = pt_policy
        self.fallback_engine = fallback_engine
        self.backend = resolve_pi05_megakernel_backend(
            pt_policy,
            backend=backend,
            backend_spec=backend_spec,
            checkpoint_path=checkpoint_path,
            mesh_device=mesh_device,
        )
        self.supports_rtc_trained = bool(getattr(self.backend, "supports_rtc_trained", False))

    def _invoke_backend(self, **call_kwargs: Any) -> torch.Tensor | np.ndarray:
        if hasattr(self.backend, "sample_actions"):
            fn = self.backend.sample_actions
        elif hasattr(self.backend, "predict_action_chunk"):
            fn = self.backend.predict_action_chunk
        elif callable(self.backend):
            fn = self.backend
        else:
            raise TypeError(f"Unsupported tt-pi-0.5 backend object: {type(self.backend)!r}")

        sig = inspect.signature(fn)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return fn(**call_kwargs)
        filtered = {k: v for k, v in call_kwargs.items() if k in params}
        return fn(**filtered)

    @torch.no_grad()
    def sample_actions(
        self,
        images,
        img_masks,
        tokens,
        masks,
        states=None,
        state_masks=None,
        noise=None,
        num_steps=None,
        **kwargs,
    ) -> torch.Tensor:
        from lerobot.policies.pi05.modeling_pi05 import _prepare_trained_rtc_prefix

        m = self.pt_policy.model
        cfg = self.pt_policy.config
        if num_steps is None:
            num_steps = cfg.num_inference_steps

        bsize = int(tokens.shape[0])
        device = tokens.device
        seq_s = int(cfg.chunk_size)
        max_action_dim = int(cfg.max_action_dim)

        if noise is None:
            noise = m.sample_noise((bsize, seq_s, max_action_dim), device)
        else:
            noise = noise.to(device=device, dtype=torch.float32)

        hard_prefix = None
        hard_prefix_mask = None
        if m._rtc_enabled():
            if m.rtc_processor is None:
                raise ValueError("RTC is enabled in config but PI05Pytorch has no RTCProcessor")
            rtc_mode = m.rtc_processor.rtc_config.mode
            if rtc_mode == "trained":
                if not self.supports_rtc_trained:
                    if self.fallback_engine is not None:
                        return self.fallback_engine.sample_actions(
                            images,
                            img_masks,
                            tokens,
                            masks,
                            states=states,
                            state_masks=state_masks,
                            noise=noise,
                            num_steps=num_steps,
                            **kwargs,
                        )
                    raise NotImplementedError(
                        "Configured tt-pi-0.5 megakernel backend does not advertise supports_rtc_trained=True "
                        "and no fallback TTPI05InferenceEngine was provided."
                    )
                training_max_delay = int(getattr(cfg, "rtc_training_max_delay", 0))
                if training_max_delay <= 0:
                    raise ValueError(
                        "RTC mode='trained' requires a checkpoint trained with policy.rtc_training_max_delay > 0."
                    )
                hard_prefix, hard_prefix_mask = _prepare_trained_rtc_prefix(
                    noise,
                    kwargs.get("prev_chunk_left_over"),
                    int(kwargs.get("inference_delay") or 0),
                    training_max_delay,
                )
            else:
                raise NotImplementedError(f"Unsupported RTC mode {rtc_mode!r} for TTPI05MegakernelAdapter")

        raw_out = self._invoke_backend(
            images=images,
            img_masks=img_masks,
            tokens=tokens,
            masks=masks,
            states=states,
            state_masks=state_masks,
            noise=noise,
            num_steps=num_steps,
            hard_prefix=hard_prefix,
            hard_prefix_mask=hard_prefix_mask,
            inference_delay=kwargs.get("inference_delay"),
            prev_chunk_left_over=kwargs.get("prev_chunk_left_over"),
            execution_horizon=kwargs.get("execution_horizon"),
        )
        if isinstance(raw_out, np.ndarray):
            out = torch.from_numpy(np.array(raw_out, dtype=np.float32, copy=True))
        elif isinstance(raw_out, torch.Tensor):
            out = raw_out.detach().to(dtype=torch.float32)
        else:
            raise TypeError(f"Megakernel returned unsupported action type: {type(raw_out)!r}")

        if out.ndim == 2:
            out = out.unsqueeze(0)
        if out.shape[-1] < max_action_dim:
            out = torch.nn.functional.pad(out, (0, max_action_dim - out.shape[-1]))
        expected = (bsize, seq_s, max_action_dim)
        if tuple(out.shape) != expected:
            raise ValueError(f"Megakernel returned shape {tuple(out.shape)}, expected {expected}")
        return out.to(device=device, dtype=torch.float32)


def attach_tt_pi05_megakernel(
    policy: Any,
    *,
    backend: Any = None,
    backend_spec: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    mesh_device: Any = None,
    fallback_engine: Any = None,
) -> TTPI05MegakernelAdapter:
    """Attach an external ``changh95/tt-pi-0.5`` megakernel onto an unmodified ``PI05Policy``."""
    adapter = TTPI05MegakernelAdapter(
        policy,
        backend=backend,
        backend_spec=backend_spec,
        checkpoint_path=checkpoint_path,
        mesh_device=mesh_device,
        fallback_engine=fallback_engine,
    )
    policy.model.sample_actions = adapter.sample_actions
    policy._tt_inference_engine = adapter
    return adapter
