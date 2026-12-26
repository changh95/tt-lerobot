"""Upstream-identical ``tt-lerobot-rollout`` wrapper over ``lerobot.scripts.lerobot_rollout``.

Accepts the **exact same ``RolloutConfig`` CLI flags and YAML configs** as ``lerobot-rollout``:
  - **Local Blackhole inference** (``--inference.type=sync`` or ``--inference.type=rtc``):
    opens a single Blackhole device (unless resolved to a persistent megakernel, which owns the
    Blackhole chip directly via ``open_megakernel_device`` with 64 KiB L1 cut), attaches the
    appropriate Blackhole engine directly inside ``build_rollout_context``, and runs unmodified
    upstream strategies (``SimRobot``, ``SO101``, ``BiSO101``, dataset recording, interactive
    mode, System 2 planner, Rerun).
  - **Remote Zenoh client** (``--inference.type=remote``): connects to a running
    ``tt-lerobot-policy-server`` without touching any local Blackhole chip.

Select Blackhole engine via ``--engine=auto|ttml|megakernel`` OR
``TT_LEROBOT_ENGINE=auto|ttml|megakernel`` (default ``auto``) across ALL 14 megakernel policies.
"""

import os
import sys
from typing import Any, List, Optional

from lerobot.configs import parser
from lerobot.processor import PolicyProcessorPipeline
from lerobot.rollout import context as rollout_ctx
from lerobot.rollout.context import RemoteInferenceConfig
from lerobot.scripts import lerobot_rollout
from lerobot.scripts.lerobot_rollout import RolloutConfig
from lerobot.utils.import_utils import register_third_party_plugins

from tt_lerobot.serve.megakernel_adapter import (
    MEGAKERNEL_ONLY_POLICIES,
    load_megakernel_policy,
    make_identity_megakernel_processors,
)
from tt_lerobot.serve.tt_pi05_adapter import resolve_effective_engine


def run_rollout_on_blackhole(
    cfg: RolloutConfig,
    *,
    engine: Optional[str] = None,
    backend_spec: Optional[str] = None,
    use_tt_vision: Optional[bool] = None,
) -> None:
    """Execute upstream ``RolloutConfig`` with automatic local Blackhole policy acceleration."""
    if isinstance(cfg.inference, RemoteInferenceConfig):
        lerobot_rollout.rollout.__wrapped__(cfg)
        return

    if cfg.policy is None:
        raise ValueError("--policy.path is required for local Blackhole rollout")

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    engine = engine or os.environ.get("TT_LEROBOT_ENGINE", "auto")
    backend_spec = backend_spec or os.environ.get("TT_LEROBOT_BACKEND_SPEC")
    if use_tt_vision is None:
        use_tt_vision = os.environ.get("TT_NO_TT_VISION", "0") != "1"

    policy_type = getattr(cfg.policy, "type", None)
    rtc_cfg = getattr(cfg.inference, "rtc", None) or getattr(cfg.policy, "rtc_config", None)
    rtc_enabled = bool(rtc_cfg is not None and getattr(rtc_cfg, "enabled", False))
    rtc_trained = bool(rtc_enabled and getattr(rtc_cfg, "mode", None) == "trained")
    effective_engine = resolve_effective_engine(
        policy_type,
        engine,
        rtc_trained=rtc_trained,
        rtc_enabled=rtc_enabled,
        backend_spec=backend_spec,
    )
    is_mk_only = effective_engine == "megakernel" and policy_type in MEGAKERNEL_ONLY_POLICIES

    cfg.device = "cpu"
    cfg.use_torch_compile = False

    opened_ttml_mesh = effective_engine != "megakernel"
    ttml_mod = None
    if opened_ttml_mesh:
        import ttml as ttml_mod

        ttml_mod.open_device_mesh(ttml_mod.Mesh((1, 1), ("tp", "dp")))

    attached_engines: List[Any] = []
    orig_loader = rollout_ctx._load_pretrained_policy
    orig_make_procs = getattr(rollout_ctx, "make_pre_post_processors", None)

    def _tt_load_pretrained_policy(policy_config):
        if is_mk_only:
            pol = load_megakernel_policy(
                getattr(policy_config, "type", policy_type),
                getattr(policy_config, "pretrained_path", None),
                config=policy_config,
                n_action_steps=getattr(policy_config, "n_action_steps", None),
            )
            attached_engines.append(pol)
            return pol
        policy = orig_loader(policy_config)
        policy.to("cpu").eval()
        if effective_engine == "megakernel":
            from tt_lerobot.serve.megakernel_adapter import attach_tt_megakernel

            eng = attach_tt_megakernel(
                policy,
                weights_repo=str(policy_config.pretrained_path) if getattr(policy_config, "pretrained_path", None) else None,
                backend_spec=backend_spec,
            )
        else:
            from tt_lerobot.serve.engines import attach_tt_inference

            eng = attach_tt_inference(
                policy,
                engine=effective_engine,
                backend_spec=backend_spec,
                use_tt_vision=use_tt_vision,
            )
        attached_engines.append(eng)
        return policy

    def _tt_make_pre_post_processors(*args, **kwargs):
        if is_mk_only:
            return make_identity_megakernel_processors()
        return orig_make_procs(*args, **kwargs)

    rollout_ctx._load_pretrained_policy = _tt_load_pretrained_policy
    if is_mk_only and orig_make_procs is not None:
        rollout_ctx.make_pre_post_processors = _tt_make_pre_post_processors
    try:
        lerobot_rollout.rollout.__wrapped__(cfg)
    finally:
        rollout_ctx._load_pretrained_policy = orig_loader
        if orig_make_procs is not None:
            rollout_ctx.make_pre_post_processors = orig_make_procs
        for eng in attached_engines:
            if eng is not None and hasattr(eng, "close"):
                eng.close()
        if opened_ttml_mesh and ttml_mod is not None:
            ttml_mod.close_device_mesh()


_CLI_ENGINE: Optional[str] = None


@parser.wrap()
def _rollout_cli(cfg: RolloutConfig) -> None:
    run_rollout_on_blackhole(cfg, engine=_CLI_ENGINE)


def main() -> None:
    global _CLI_ENGINE
    _CLI_ENGINE = None
    cleaned: List[str] = [sys.argv[0]]
    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg.startswith("--engine="):
            _CLI_ENGINE = arg.split("=", 1)[1]
            i += 1
        elif arg == "--engine" and i + 1 < len(sys.argv):
            _CLI_ENGINE = sys.argv[i + 1]
            i += 2
        else:
            cleaned.append(arg)
            i += 1
    sys.argv = cleaned
    register_third_party_plugins()
    _rollout_cli()


if __name__ == "__main__":
    main()
