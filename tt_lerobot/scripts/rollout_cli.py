"""Upstream-identical ``tt-lerobot-rollout`` wrapper over ``lerobot.scripts.lerobot_rollout``.

Accepts the **exact same ``RolloutConfig`` CLI flags and YAML configs** as ``lerobot-rollout``:
  - **Local Blackhole inference** (``--inference.type=sync`` or ``--inference.type=rtc``):
    opens a single Blackhole device (unless resolved to external megakernel), attaches
    ``attach_tt_inference(policy)`` directly inside ``build_rollout_context``, and runs
    unmodified upstream strategies (``SimRobot``, ``SO101``, ``BiSO101``, dataset recording,
    interactive mode, System 2 planner, Rerun).
  - **Remote Zenoh client** (``--inference.type=remote``): connects to a running
    ``tt-lerobot-policy-server`` without touching any local Blackhole chip.

Select Blackhole engine via ``TT_LEROBOT_ENGINE=auto|ttml|megakernel`` (default ``auto``).
"""

import os
from typing import Any, List

from lerobot.configs import parser
from lerobot.rollout import context as rollout_ctx
from lerobot.rollout.context import RemoteInferenceConfig
from lerobot.scripts import lerobot_rollout
from lerobot.scripts.lerobot_rollout import RolloutConfig
from lerobot.utils.import_utils import register_third_party_plugins

from tt_lerobot.serve.tt_pi05_adapter import resolve_effective_engine


def run_rollout_on_blackhole(cfg: RolloutConfig) -> None:
    """Execute upstream ``RolloutConfig`` with automatic local Blackhole policy acceleration."""
    if isinstance(cfg.inference, RemoteInferenceConfig):
        lerobot_rollout.rollout.__wrapped__(cfg)
        return

    import ttml
    from tt_lerobot.serve.engines import attach_tt_inference

    if cfg.policy is None:
        raise ValueError("--policy.path is required for local Blackhole rollout")

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    engine = os.environ.get("TT_LEROBOT_ENGINE", "auto")
    backend_spec = os.environ.get("TT_LEROBOT_BACKEND_SPEC")
    use_tt_vision = os.environ.get("TT_NO_TT_VISION", "0") != "1"

    rtc_cfg = getattr(cfg.inference, "rtc", None) or getattr(cfg.policy, "rtc_config", None)
    rtc_trained = bool(
        rtc_cfg is not None and getattr(rtc_cfg, "enabled", False) and getattr(rtc_cfg, "mode", None) == "trained"
    )
    effective_engine = resolve_effective_engine(
        getattr(cfg.policy, "type", None),
        engine,
        rtc_trained=rtc_trained,
        backend_spec=backend_spec,
    )

    cfg.device = "cpu"
    cfg.use_torch_compile = False

    opened_ttml_mesh = effective_engine != "megakernel"
    if opened_ttml_mesh:
        ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))

    attached_engines: List[Any] = []
    orig_loader = rollout_ctx._load_pretrained_policy

    def _tt_load_pretrained_policy(policy_config):
        policy = orig_loader(policy_config)
        policy.to("cpu").eval()
        eng = attach_tt_inference(
            policy,
            engine=effective_engine,
            backend_spec=backend_spec,
            use_tt_vision=use_tt_vision,
        )
        attached_engines.append(eng)
        return policy

    rollout_ctx._load_pretrained_policy = _tt_load_pretrained_policy
    try:
        lerobot_rollout.rollout.__wrapped__(cfg)
    finally:
        rollout_ctx._load_pretrained_policy = orig_loader
        for eng in attached_engines:
            if eng is not None and hasattr(eng, "close"):
                eng.close()
        if opened_ttml_mesh:
            ttml.close_device_mesh()


@parser.wrap()
def _rollout_cli(cfg: RolloutConfig) -> None:
    run_rollout_on_blackhole(cfg)


def main() -> None:
    register_third_party_plugins()
    _rollout_cli()


if __name__ == "__main__":
    main()
