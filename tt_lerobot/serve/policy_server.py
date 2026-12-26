"""Blackhole-accelerated Zenoh ``lerobot-policy-server`` (Priority 2).

Drop-in replacement for upstream ``lerobot-policy-server`` that loads any SmolVLA or π0.5
checkpoint, attaches ``tt_lerobot.serve.attach_tt_inference(policy)`` on Tenstorrent Blackhole,
warms up all supported modes (including ``chunk`` and ``rtc_trained``), and serves over
unmodified LeRobot ``PolicyRunner`` + ``SessionWorker`` + ``PolicyServer`` (Zenoh).

Usage:
  source scripts/tt_env.sh 1chip 0
  tt-lerobot-policy-server --config_path=server.yaml
"""

import logging
import os
import signal
from collections.abc import Callable
from copy import deepcopy
from dataclasses import fields, replace
from typing import Any, cast

import numpy as np
import torch

from lerobot import __version__
from lerobot.configs import PreTrainedConfig, parser
from lerobot.inference import ExecutionMode, ObservationSnapshot, PolicyRunner
from lerobot.policies import (
    PreTrainedPolicy,
    get_policy_class,
    has_peft_adapter_config,
    make_pre_post_processors,
)
from lerobot.processor import PolicyProcessorPipeline
from lerobot.remote_inference import (
    PROTOCOL_VERSION,
    PolicyServer,
    ServerConfig,
    SessionWorker,
)
from lerobot.remote_inference.deployment import (
    _inference_identity,
    artifact_identity,
    resolve_artifact,
)
from lerobot.transport import ZenohTransport
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.utils import init_logging

from .megakernel_adapter import (
    MEGAKERNEL_ONLY_POLICIES,
    load_megakernel_policy,
    load_policy_config_safe,
    make_identity_megakernel_processors,
)
from .tt_pi05_adapter import resolve_effective_engine

logger = logging.getLogger(__name__)


def _resolve_server_engine(cfg: ServerConfig, requested_engine: str | None = None) -> str:
    """Resolve effective engine ('ttml' | 'megakernel') and fail fast on invalid RTC combinations."""
    path = resolve_artifact(cfg.model.repo_or_path, cfg.model.revision)
    policy_cfg = load_policy_config_safe(path, trust_remote_code=cfg.model.trust_remote_code)
    modes = tuple(ExecutionMode(mode) for mode in cfg.execution.supported_modes)
    rtc_trained = ExecutionMode.RTC_TRAINED in modes
    rtc_enabled = any(mode != ExecutionMode.CHUNK for mode in modes)
    return resolve_effective_engine(
        getattr(policy_cfg, "type", None),
        requested_engine,
        rtc_trained=rtc_trained,
        rtc_enabled=rtc_enabled,
    )


def load_tt_deployment(
    cfg: ServerConfig,
    *,
    engine: str | None = None,
    backend: Any = None,
    backend_spec: str | None = None,
    use_tt_vision: bool = True,
) -> tuple[PolicyRunner, str]:
    """Load, attach Blackhole TT inference engine, pin artifact identity, and warm up."""
    action_feature = cfg.action_feature
    if action_feature is None:
        raise ValueError("Explicit canonical features and action_feature are required")
    path = resolve_artifact(cfg.model.repo_or_path, cfg.model.revision)
    artifacts = {"checkpoint": path}
    policy_cfg = load_policy_config_safe(path, trust_remote_code=cfg.model.trust_remote_code)

    execution_steps = cfg.execution.n_action_steps
    if execution_steps is not None:
        if "n_action_steps" not in {f.name for f in fields(policy_cfg)}:
            raise ValueError("Checkpoint config has no configurable n_action_steps execution slice")
        prediction_steps = getattr(policy_cfg, "chunk_size", None)
        if isinstance(prediction_steps, int) and execution_steps > prediction_steps:
            raise ValueError("execution.n_action_steps exceeds the checkpoint prediction horizon")
        policy_cfg = replace(policy_cfg, n_action_steps=execution_steps)

    policy_cfg.pretrained_path = path
    # Keep host preprocessing on CPU; Blackhole executes the policy via ttml or persistent megakernel.
    policy_cfg.device = "cpu"

    modes = tuple(ExecutionMode(mode) for mode in cfg.execution.supported_modes)
    rtc_trained = ExecutionMode.RTC_TRAINED in modes
    rtc_enabled = any(mode != ExecutionMode.CHUNK for mode in modes)
    if rtc_enabled:
        policy_cfg.rtc_config = deepcopy(cfg.execution.rtc)

    resolved_engine = resolve_effective_engine(
        policy_cfg.type,
        engine,
        rtc_trained=rtc_trained,
        rtc_enabled=rtc_enabled,
        backend=backend,
        backend_spec=backend_spec,
    )
    resolved_backend_spec = backend_spec or os.environ.get("TT_PI05_BACKEND")

    if resolved_engine == "megakernel" and policy_cfg.type in MEGAKERNEL_ONLY_POLICIES:
        policy = load_megakernel_policy(
            policy_cfg.type,
            path,
            config=policy_cfg,
            n_action_steps=execution_steps,
        )
        preprocessor, postprocessor = make_identity_megakernel_processors()
    else:
        policy_class = get_policy_class(policy_cfg.type)
        if policy_cfg.use_peft and has_peft_adapter_config(path):
            from peft import PeftConfig, PeftModel

            adapter = PeftConfig.from_pretrained(str(path))
            base = resolve_artifact(adapter.base_model_name_or_path, adapter.revision)
            artifacts["base"] = base
            policy = policy_class.from_pretrained(base, config=policy_cfg)
            policy = cast(PreTrainedPolicy, PeftModel.from_pretrained(policy, path, config=adapter))
        else:
            policy = policy_class.from_pretrained(path, config=policy_cfg)

        policy.to("cpu").eval()
        if resolved_engine == "megakernel":
            from .megakernel_adapter import attach_tt_megakernel

            attach_tt_megakernel(
                policy,
                weights_repo=str(path),
                backend=backend,
                backend_spec=resolved_backend_spec,
            )
        else:
            from .engines import attach_tt_inference

            attach_tt_inference(
                policy,
                engine=resolved_engine,
                backend=backend,
                backend_spec=resolved_backend_spec,
                use_tt_vision=use_tt_vision,
            )

        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy_cfg,
            pretrained_path=path,
            preprocessor_overrides={
                "device_processor": {"device": "cpu"},
                "rename_observations_processor": {"rename_map": {}},
            },
        )
    runner = PolicyRunner(
        policy,
        preprocessor,
        postprocessor,
        action_interval=1 / cfg.execution.action_fps,
        features=tuple(cfg.features),
        action_feature=action_feature,
        modes=modes,
        robot_type=cfg.robot_type,
        language_enabled=cfg.language.enabled,
        max_text_input=cfg.language.max_input_chars,
        max_text_output=cfg.language.max_output_chars,
    )
    if execution_steps is not None and runner.capabilities.execution_steps != execution_steps:
        raise ValueError("Loaded policy does not honor the requested execution.n_action_steps slice")

    identity = artifact_identity(artifacts, _inference_identity(cfg, policy_cfg))

    warmup = ObservationSnapshot(
        {feature.name: np.zeros(feature.shape, dtype=feature.dtype) for feature in cfg.features},
        0.0,
        "warmup",
        observation_id="warmup",
    )
    try:
        for mode in runner.capabilities.modes:
            previous = None
            for _ in range(cfg.execution.warmup_calls):
                previous = runner.predict(
                    warmup,
                    mode=mode,
                    inference_delay=(
                        min(1, runner.capabilities.training_max_delay)
                        if previous is not None and mode is ExecutionMode.RTC_TRAINED
                        else 0
                    ),
                    model_continuation=None if previous is None else previous.model_actions,
                    canonical_continuation=None if previous is None else previous.canonical_actions,
                )
    finally:
        runner.reset(full=True)
    return runner, identity


@parser.wrap()
def serve(cfg: ServerConfig) -> None:
    """Serve a Blackhole-accelerated LeRobot deployment over Zenoh."""
    init_logging(console_level=cfg.log_level)
    logger.info("TT Blackhole Policy Server lerobot_version=%s protocol=%s", __version__, PROTOCOL_VERSION)
    requested_engine = os.environ.get("TT_LEROBOT_ENGINE", "auto")
    resolved_engine = _resolve_server_engine(cfg, requested_engine)
    if resolved_engine != requested_engine:
        logger.info("Auto-selected Blackhole inference engine=%s (requested=%s)", resolved_engine, requested_engine)
    opened_ttml_mesh = resolved_engine != "megakernel"
    ttml_mod = None
    if opened_ttml_mesh:
        import ttml as ttml_mod

        ttml_mod.open_device_mesh(ttml_mod.Mesh((1, 1), ("tp", "dp")))
    runner = None
    try:
        runner, identity = load_tt_deployment(cfg, engine=resolved_engine)
        worker = SessionWorker(
            runner,
            deployment=cfg.deployment,
            artifact_identity=identity,
            semantics=cfg.semantics,
            action_deadline_s=cfg.execution.action_deadline_s,
            language_deadline_s=cfg.language.deadline_s,
            idle_timeout_s=cfg.execution.idle_timeout_s,
            max_input_chars=cfg.language.max_input_chars,
            max_output_chars=cfg.language.max_output_chars,
        )
        server = PolicyServer(worker, ZenohTransport(cfg.zenoh))
        logger.info(
            "Blackhole deployment ready: name=%s engine=%s instance=%s modes=%s action_rate=%.1f Hz horizon=%.3fs",
            cfg.deployment,
            resolved_engine,
            worker.instance_id,
            ",".join(mode.value for mode in runner.capabilities.modes),
            1 / runner.capabilities.action_interval,
            runner.capabilities.execution_steps * runner.capabilities.action_interval,
        )
        previous_handlers = {
            sig: signal.signal(sig, lambda signum, _: server.stop(reason=signal.Signals(signum).name))
            for sig in (signal.SIGTERM, signal.SIGINT)
        }
        try:
            server.serve()
        finally:
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
    finally:
        if runner is not None:
            pol = getattr(runner, "_policy", None) or getattr(runner, "policy", None)
            eng = getattr(pol, "_tt_inference_engine", None) if pol is not None else None
            if eng is not None and hasattr(eng, "close"):
                eng.close()
            elif pol is not None and hasattr(pol, "close"):
                pol.close()
        if opened_ttml_mesh and ttml_mod is not None:
            ttml_mod.close_device_mesh()


def main() -> None:
    import sys

    # Support optional --engine=auto|megakernel|ttml convenience flag alongside TT_LEROBOT_ENGINE
    cleaned: list[str] = [sys.argv[0]]
    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg.startswith("--engine="):
            os.environ["TT_LEROBOT_ENGINE"] = arg.split("=", 1)[1]
            i += 1
        elif arg == "--engine" and i + 1 < len(sys.argv):
            os.environ["TT_LEROBOT_ENGINE"] = sys.argv[i + 1]
            i += 2
        else:
            cleaned.append(arg)
            i += 1
    sys.argv = cleaned
    register_third_party_plugins()
    cast(Callable[[], None], serve)()


if __name__ == "__main__":
    main()
