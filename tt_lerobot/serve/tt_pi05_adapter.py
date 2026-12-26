"""Pluggable adapter wiring ``changh95/tt-pi-0.5`` (53 ms Blackhole megakernel) into LeRobot.

Allows ``tt-lerobot-policy-server`` (Zenoh + ``PolicyRunner``) and ``tt-lerobot-eval`` to run either:
  - ``engine="ttml"`` (default): built-in Blackhole ``ttnn`` SigLIP-SO400M + ``ttml``
    18-layer PaliGemma-2B KV-cache + Gemma-300M AdaRMS Euler denoiser (`~255 ms`, supports
    both ``chunk`` and ``rtc_trained``).
  - ``engine="megakernel"``: ``changh95/tt-pi-0.5`` ``PI05MegakernelTTNN`` (`~53.5 ms`,
    3 persistent ``ttnn.generic_op`` programs captured in a Metal trace) dropped straight into
    unmodified LeRobot ``PI05Policy.model.sample_actions``.

Auto-discovery order for ``engine="megakernel"``:
  1. Explicit ``backend`` instance or ``backend_spec`` / ``TT_PI05_BACKEND="pkg.mod:Class"``.
  2. Built-in ``TTPI05RepoBackend`` probing ``TT_PI05_REPO``, sibling ``../tt-pi-0.5``,
     ``~/experiments/tt-pi-0.5``, or an already-importable ``models.experimental.pi0``.
  3. Third-party installed packages (``tt_pi05``, ``tt_pi_0_5``, ``pi05_ttnn``).
"""

from __future__ import annotations

import importlib
import inspect
import os
import sys
from pathlib import Path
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


def _find_tt_pi05_repo(repo_path: Optional[str | Path] = None) -> Optional[Path]:
    """Locate a local checkout of ``changh95/tt-pi-0.5``."""
    candidates: list[Path] = []
    if repo_path is not None:
        candidates.append(Path(repo_path))
    env_repo = os.environ.get("TT_PI05_REPO")
    if env_repo:
        candidates.append(Path(env_repo))
    # Sibling of tt-lerobot workspace (e.g. /home/ttuser/experiments/tt-pi-0.5)
    workspace_parent = Path(__file__).resolve().parents[3]
    candidates.append(workspace_parent / "tt-pi-0.5")
    candidates.append(Path.home() / "experiments" / "tt-pi-0.5")

    for cand in candidates:
        if (cand / "models" / "experimental" / "pi0" / "tt" / "ttnn_pi05_model.py").is_file():
            return cand.resolve()
    return None


def is_pi05_megakernel_available(
    *,
    backend: Any = None,
    backend_spec: Optional[str] = None,
    repo_path: Optional[str | Path] = None,
) -> bool:
    """Return True if a ``changh95/tt-pi-0.5`` megakernel backend can be resolved without opening a device."""
    if backend is not None:
        return True
    if backend_spec or os.environ.get("TT_PI05_BACKEND"):
        return True
    if _find_tt_pi05_repo(repo_path) is not None:
        return True
    try:
        if importlib.util.find_spec("models.experimental.pi0.tt.ttnn_pi05_model") is not None:
            return True
    except (ImportError, ModuleNotFoundError):
        pass
    for pkg in ("tt_pi05", "tt_pi_0_5", "pi05_ttnn"):
        try:
            if importlib.util.find_spec(pkg) is not None:
                return True
        except (ImportError, ModuleNotFoundError):
            continue
    return False


def resolve_effective_engine(
    policy_type: Optional[str],
    requested_engine: Optional[str] = None,
    *,
    rtc_trained: bool = False,
    rtc_enabled: bool = False,
    backend: Any = None,
    backend_spec: Optional[str] = None,
    has_fallback: bool = False,
) -> str:
    """Resolve ``engine`` (``'auto'`` | ``'ttml'`` | ``'megakernel'``) across all 14 megakernel policies & RTC.

    Call this *before* opening ``ttml.open_device_mesh`` so a ``megakernel`` run can open the
    Blackhole chip directly via ``open_megakernel_device`` / ``open_pi05_device`` (with trace
    region + 64 KiB worker-L1 cut) without UMD device contention.
    """
    from .megakernel_adapter import (
        MEGAKERNEL_ONLY_POLICIES,
        SUPPORTED_MEGAKERNEL_POLICIES,
        TTML_RTC_POLICIES,
        is_megakernel_available,
    )

    eng = (requested_engine or os.environ.get("TT_LEROBOT_ENGINE") or "ttml").strip().lower()
    if eng not in ("auto", "ttml", "megakernel"):
        raise ValueError(f"Unsupported TT_LEROBOT_ENGINE={eng!r}; expected 'auto', 'ttml', or 'megakernel'.")

    pt = str(policy_type).strip().lower() if policy_type is not None else None
    needs_ttml_rtc = bool(rtc_trained or rtc_enabled)

    if eng == "auto":
        if needs_ttml_rtc:
            if pt in MEGAKERNEL_ONLY_POLICIES:
                raise ValueError(
                    f"RTC is not supported for megakernel-only policy {pt!r}. "
                    f"RTC ('trained'/'guided') is supported on Blackhole ttml for {sorted(TTML_RTC_POLICIES)}."
                )
            return "ttml"
        if pt in SUPPORTED_MEGAKERNEL_POLICIES and is_megakernel_available(
            pt, backend=backend, backend_spec=backend_spec
        ):
            return "megakernel"
        return "ttml"

    if eng == "megakernel":
        if pt is not None and pt not in SUPPORTED_MEGAKERNEL_POLICIES:
            raise ValueError(
                f"engine='megakernel' supports {sorted(SUPPORTED_MEGAKERNEL_POLICIES)}, "
                f"not {policy_type!r}. Use engine='ttml' or engine='auto'."
            )
        explicit_custom_backend = backend is not None or bool(
            backend_spec or (pt in (None, "pi05") and os.environ.get("TT_PI05_BACKEND"))
        )
        backend_supports_rtc = bool(getattr(backend, "supports_rtc_trained", False)) if backend is not None else False
        if needs_ttml_rtc and not has_fallback and not backend_supports_rtc and not explicit_custom_backend:
            raise ValueError(
                f"TT_LEROBOT_ENGINE='megakernel' ({pt or 'pi05'}) currently supports "
                "chunk-only execution (supports_rtc_trained=False), but this deployment requests RTC.\n"
                "Fix: set TT_LEROBOT_ENGINE='ttml' (built-in Blackhole ttml engine with full rtc_trained and "
                "rtc_guided support) or TT_LEROBOT_ENGINE='auto'."
            )
    return eng


def _ensure_tt_pi05_importable(repo_path: Optional[str | Path] = None) -> Path:
    """Ensure ``models.experimental.pi0`` from ``changh95/tt-pi-0.5`` is importable without clashing with ``tt-metal``."""
    # QuietBox 2 (p300c, 11x10 compute grid) and standard tt-metal runtimes use PI05_DISPATCH=tensix.
    os.environ.setdefault("PI05_DISPATCH", "tensix")

    resolved = _find_tt_pi05_repo(repo_path)
    if resolved is not None:
        repo_str = str(resolved)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        # If tt-metal's `models` or `models.experimental` package was already imported earlier
        # in the same process, extend its __path__ so `models.experimental.pi0` resolves cleanly.
        models_mod = sys.modules.get("models")
        models_dir = str(resolved / "models")
        if models_mod is not None and hasattr(models_mod, "__path__") and models_dir not in models_mod.__path__:
            models_mod.__path__.insert(0, models_dir)
        exp_mod = sys.modules.get("models.experimental")
        exp_dir = str(resolved / "models" / "experimental")
        if exp_mod is not None and hasattr(exp_mod, "__path__") and exp_dir not in exp_mod.__path__:
            exp_mod.__path__.insert(0, exp_dir)
        return resolved

    # Fallback: check if already installed/importable on sys.path
    spec = importlib.util.find_spec("models.experimental.pi0.tt.ttnn_pi05_model")
    if spec is None or spec.origin is None:
        raise ImportError(
            "Could not locate changh95/tt-pi-0.5 checkout (models/experimental/pi0/tt/ttnn_pi05_model.py). "
            "Clone https://github.com/changh95/tt-pi-0.5 and set TT_PI05_REPO=/path/to/tt-pi-0.5."
        )
    return Path(spec.origin).resolve().parents[4]


class _InMemoryPI0WeightLoader:
    """Zero-copy in-memory weight loader for ``PI05MegakernelTTNN`` directly from a LeRobot ``PI05Policy``."""

    def __init__(self, pt_policy: Any, categorize_weights_fn: Any) -> None:
        sd = {k: v.detach().cpu().contiguous() for k, v in pt_policy.model.state_dict().items()}
        cw = categorize_weights_fn(sd)
        # transformers >= 5.22 flattened `vision_tower.vision_model.*` -> `vision_tower.*`
        vis = {}
        for k, v in cw["vlm_vision"].items():
            vis[k if k.startswith("vision_model.") else f"vision_model.{k}"] = v
        cw["vlm_vision"] = vis
        self.categorized_weights = cw


class TTPI05RepoBackend:
    """Live ``changh95/tt-pi-0.5`` ``PI05MegakernelTTNN`` backend (~53.5 ms on single Blackhole chip).

    Loads weights directly from an already-instantiated LeRobot ``PI05Policy`` (including
    Blackhole-trained LoRA-merged checkpoints and HF ``lerobot/pi05_base``), opens the Blackhole
    chip with ``open_pi05_device`` (64 KiB worker-L1 cut + trace region), and transparently drops
    LeRobot ``empty_cameras`` masked slots (mathematically equivalent under openpi attention).
    """

    supports_rtc_trained: bool = False

    def __init__(
        self,
        pt_policy: Any,
        *,
        mesh_device: Any = None,
        device_id: int = 0,
        num_cameras: Optional[int] = None,
        repo_path: Optional[str | Path] = None,
    ) -> None:
        self.repo_path = _ensure_tt_pi05_importable(repo_path)
        from models.experimental.pi0.common.configs import PI0ModelConfig
        from models.experimental.pi0.common.weight_loader import categorize_weights
        from models.experimental.pi0.tt.ttnn_pi05_model import PI05MegakernelTTNN, open_pi05_device

        self.pt_policy = pt_policy
        self._PI0ModelConfig = PI0ModelConfig
        self._PI05MegakernelTTNN = PI05MegakernelTTNN
        self._loader = _InMemoryPI0WeightLoader(pt_policy, categorize_weights)

        if mesh_device is not None:
            self.device = mesh_device
            self._owns_device = False
        else:
            self.device = open_pi05_device(device_id=device_id)
            self._owns_device = True

        self._model: Any = None
        self._closed = False

        # Infer real (unmasked) camera count from policy config if available
        if num_cameras is None:
            img_feats = getattr(pt_policy.config, "image_features", None)
            if isinstance(img_feats, dict) and len(img_feats) > 0:
                num_cameras = len(img_feats)
        if num_cameras is not None and 1 <= int(num_cameras) <= 4:
            self._build_model(int(num_cameras), int(pt_policy.config.num_inference_steps))

    def _build_model(self, num_cameras: int, num_steps: int) -> None:
        if self._model is not None:
            self._model.close()
            self._model = None
        cfg = self._PI0ModelConfig(
            action_dim=int(self.pt_policy.config.max_action_dim),
            action_horizon=int(self.pt_policy.config.chunk_size),
            state_dim=32,
            num_denoising_steps=int(num_steps),
            pi05=True,
            num_cameras=int(num_cameras),
        )
        self._model = self._PI05MegakernelTTNN(cfg, self._loader, self.device)

    @property
    def model(self) -> Any:
        return self._model

    def sample_actions(
        self,
        images: list[torch.Tensor],
        img_masks: list[torch.Tensor],
        tokens: torch.Tensor,
        masks: torch.Tensor,
        *,
        noise: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        prompt_bucket: Optional[int] = None,
        **kwargs,
    ) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("TTPI05RepoBackend was closed")
        steps = int(num_steps if num_steps is not None else self.pt_policy.config.num_inference_steps)

        # Drop masked empty_cameras slots (openpi's masked slots are padding keys that don't advance positions).
        active_images: list[torch.Tensor] = []
        active_masks: list[torch.Tensor] = []
        for img, m in zip(images, img_masks, strict=False):
            mb = torch.as_tensor(m).bool()
            if bool(mb.all()):
                active_images.append(img)
                active_masks.append(mb)
            elif bool(mb.any()):
                raise RuntimeError(
                    "TTPI05RepoBackend requires each camera slot to be uniformly valid or uniformly masked"
                )
        if not active_images:
            raise RuntimeError("TTPI05RepoBackend received zero valid (unmasked) cameras")

        if (
            self._model is None
            or self._model.cameras != len(active_images)
            or self._model.config.num_denoising_steps != steps
        ):
            self._build_model(len(active_images), steps)

        return self._model.sample_actions(
            active_images,
            active_masks,
            tokens,
            lang_masks=masks,
            noise=noise,
            prompt_bucket=prompt_bucket,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._model is not None:
            try:
                self._model.close()
            finally:
                self._model = None
        if self._owns_device and self.device is not None:
            import ttnn

            try:
                ttnn.close_device(self.device)
            finally:
                self.device = None


_DEFAULT_CANDIDATE_SPECS = (
    "tt_lerobot.serve.tt_pi05_adapter:TTPI05RepoBackend",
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
    """Resolve and instantiate a ``changh95/tt-pi-0.5`` megakernel backend."""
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
        "Could not locate a changh95/tt-pi-0.5 megakernel backend.\n"
        "Clone https://github.com/changh95/tt-pi-0.5 (set TT_PI05_REPO) and/or set TT_PI05_BACKEND='pkg.mod:Class'.\n"
        "Tried:\n  - " + "\n  - ".join(errors)
    )


class TTPI05MegakernelAdapter:
    """Drop-in ``PI05Pytorch.sample_actions`` adapter wrapping ``changh95/tt-pi-0.5`` megakernel."""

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

    def close(self) -> None:
        if hasattr(self.backend, "close"):
            self.backend.close()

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
    """Attach a ``changh95/tt-pi-0.5`` megakernel onto an unmodified ``PI05Policy``."""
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
