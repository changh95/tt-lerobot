"""Blackhole-accelerated simulation evaluation CLI (``tt-lerobot-eval``).

Supports **both**:
  1. **Exact upstream ``lerobot-eval`` CLI & YAML configs** (``@parser.wrap()`` over
     ``lerobot.configs.eval.EvalPipelineConfig``):
       ``--policy.path=...``, ``--policy.temporal_ensemble_coeff=...``,
       ``--env.type=pusht|libero``, ``--env.task=...``, ``--env.task_ids=[0]``,
       ``--eval.n_episodes=...``, ``--eval.batch_size=...``, ``--eval.recording=true``,
       ``--eval.recording_repo_id=...``, ``--eval.max_episode_steps=...``,
       ``--rename_map=...``, ``--output_dir=...``, ``--seed=...``
     Select Blackhole engine via ``--engine=auto|ttml|megakernel`` OR
     ``TT_LEROBOT_ENGINE=auto|ttml|megakernel`` (default ``auto``) across ALL 14
     Blackhole megakernel policies (``pi05`` + 13 modular persistent megakernels) and
     all ``ttml`` policies.
  2. **Legacy ``tt-lerobot-eval`` flags** (``--policy_path``, ``--env_type``, ``--engine``, ...)
     preserved automatically for backward compatibility.
"""

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from pprint import pformat
from typing import Any, Dict, List, Optional, Tuple

import torch

from lerobot.configs import parser
from lerobot.configs.eval import EvalPipelineConfig
from lerobot.envs.factory import make_env, make_env_config, make_env_pre_post_processors
from lerobot.envs.utils import close_envs
from lerobot.policies.factory import get_policy_class, make_policy, make_pre_post_processors
from lerobot.processor import PolicyProcessorPipeline, RenameObservationsProcessorStep
from lerobot.scripts.lerobot_eval import eval_policy_all
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.random_utils import set_seed

from tt_lerobot.serve.megakernel_adapter import (
    MEGAKERNEL_ONLY_POLICIES,
    load_megakernel_policy,
    load_policy_config_safe,
    make_identity_megakernel_processors,
    read_checkpoint_rename_map,
)
from tt_lerobot.serve.tt_pi05_adapter import resolve_effective_engine

_LEGACY_EVAL_FLAGS = frozenset(
    {
        "--policy_path",
        "--env_type",
        "--env_task",
        "--env_task_ids",
        "--n_episodes",
        "--batch_size",
        "--max_episode_steps",
        "--max_episodes_rendered",
        "--task",
        "--engine",
        "--backend_spec",
        "--no_tt_vision",
        "--n_action_steps",
    }
)


def _is_legacy_eval_cli(argv: List[str]) -> bool:
    if any(a.startswith("--policy.") or a.startswith("--env.") or a.startswith("--eval.") for a in argv):
        return False
    return any(a.split("=")[0] in _LEGACY_EVAL_FLAGS for a in argv)


def _extract_tt_cli_flags(argv: List[str]) -> Tuple[List[str], Dict[str, Any]]:
    """Strip TT-specific convenience flags (``--engine``, ``--backend_spec``, ``--no_tt_vision``) before draccus."""
    cleaned: List[str] = []
    opts: Dict[str, Any] = {"engine": None, "backend_spec": None, "use_tt_vision": None}
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg.startswith("--engine="):
            opts["engine"] = arg.split("=", 1)[1]
            i += 1
        elif arg == "--engine" and i + 1 < len(argv):
            opts["engine"] = argv[i + 1]
            i += 2
        elif arg.startswith("--backend_spec="):
            opts["backend_spec"] = arg.split("=", 1)[1]
            i += 1
        elif arg == "--backend_spec" and i + 1 < len(argv):
            opts["backend_spec"] = argv[i + 1]
            i += 2
        elif arg == "--no_tt_vision":
            opts["use_tt_vision"] = False
            i += 1
        else:
            cleaned.append(arg)
            i += 1
    return cleaned, opts


def _resolve_effective_rename_map(
    user_rename_map: Optional[Dict[str, str]],
    pretrained_path: Optional[str | Path],
    descriptor: Any = None,
) -> Dict[str, str]:
    """Preserve checkpoint-saved rename_map (e.g. smolvla_libero image->camera1) unless user overrides it."""
    if user_rename_map:
        return dict(user_rename_map)
    if pretrained_path is None:
        return {}
    ckpt_rm = read_checkpoint_rename_map(pretrained_path)
    if not ckpt_rm:
        return {}
    if descriptor is not None:
        desc_names = {f.name for f in getattr(descriptor, "features", ())}
        if desc_names and not all(src in desc_names for src in ckpt_rm.keys()):
            return {}
    return ckpt_rm


def eval_pipeline_on_blackhole(
    cfg: EvalPipelineConfig,
    *,
    engine: Optional[str] = None,
    backend_spec: Optional[str] = None,
    use_tt_vision: Optional[bool] = None,
    open_mesh: bool = True,
) -> Dict[str, Any]:
    """Run unmodified upstream ``EvalPipelineConfig`` on Tenstorrent Blackhole (ttml or all 14 megakernels)."""
    from lerobot.envs import descriptor_features, validate_checkpoint

    if cfg.policy is None:
        raise ValueError("Evaluation requires a policy: pass --policy.path=<dir> or --policy.type=<name>.")

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    if getattr(cfg.env, "type", None) in ("libero", "aloha", "metaworld"):
        os.environ.setdefault("MUJOCO_GL", "egl")

    engine = engine or os.environ.get("TT_LEROBOT_ENGINE", "auto")
    backend_spec = backend_spec or os.environ.get("TT_LEROBOT_BACKEND_SPEC")
    if use_tt_vision is None:
        use_tt_vision = os.environ.get("TT_NO_TT_VISION", "0") != "1"

    cfg.policy.device = "cpu"
    out_dir = Path(cfg.output_dir or "outputs/tt_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)

    envs = make_env(cfg.env, n_envs=cfg.eval.batch_size, use_async_envs=cfg.eval.use_async_envs)
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg=cfg.env, policy_cfg=cfg.policy)

    first_env = next(env for tasks in envs.values() for env in tasks.values())
    descriptor = getattr(first_env, "descriptor", None)
    effective_rename_map = _resolve_effective_rename_map(
        cfg.rename_map, cfg.policy.pretrained_path, descriptor=descriptor
    )

    policy_type = getattr(cfg.policy, "type", None)
    rtc_cfg = getattr(cfg.policy, "rtc_config", None)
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

    if descriptor is not None:
        cfg.env.features = descriptor_features(descriptor)
        if not is_mk_only:
            validate_checkpoint(
                descriptor,
                cfg.policy,
                effective_rename_map,
                env_preprocessor=env_preprocessor,
                env_postprocessor=env_postprocessor,
            )

    recording_dir = out_dir / "recordings" if cfg.eval.recording else None
    max_episodes_rendered = 0 if cfg.eval.recording else 10
    videos_dir = None if cfg.eval.recording else out_dir / "videos"

    opened_ttml_mesh = open_mesh and effective_engine != "megakernel"
    ttml_mod = None
    if opened_ttml_mesh:
        import ttml as ttml_mod

        ttml_mod.open_device_mesh(ttml_mod.Mesh((1, 1), ("tp", "dp")))

    attached_eng = None
    try:
        if is_mk_only:
            policy = load_megakernel_policy(
                policy_type,
                cfg.policy.pretrained_path,
                config=cfg.policy,
                n_action_steps=getattr(cfg.policy, "n_action_steps", None),
            )
            attached_eng = policy
            preprocessor, postprocessor = make_identity_megakernel_processors(effective_rename_map)
            # Megakernels already output physical env actions (e.g. 7D LIBERO for Cosmos3)
            env_postprocessor = PolicyProcessorPipeline(steps=[])
        else:
            policy = make_policy(cfg=cfg.policy, env_cfg=cfg.env, rename_map=effective_rename_map)
            policy.to("cpu").eval()

            preprocessor, postprocessor = make_pre_post_processors(
                policy_cfg=cfg.policy,
                pretrained_path=cfg.policy.pretrained_path,
                pretrained_revision=cfg.policy.pretrained_revision,
                preprocessor_overrides={
                    "device_processor": {"device": "cpu"},
                    "rename_observations_processor": {"rename_map": effective_rename_map},
                },
            )
            if effective_engine == "megakernel":
                from tt_lerobot.serve.megakernel_adapter import attach_tt_megakernel

                attached_eng = attach_tt_megakernel(
                    policy,
                    weights_repo=str(cfg.policy.pretrained_path) if cfg.policy.pretrained_path else None,
                    backend_spec=backend_spec,
                )
            else:
                from tt_lerobot.serve.engines import attach_tt_inference

                attached_eng = attach_tt_inference(
                    policy,
                    engine=effective_engine,
                    backend_spec=backend_spec,
                    use_tt_vision=use_tt_vision,
                )

        t0 = time.perf_counter()
        with torch.no_grad():
            info = eval_policy_all(
                envs=envs,
                policy=policy,
                env_preprocessor=env_preprocessor,
                env_postprocessor=env_postprocessor,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                n_episodes=cfg.eval.n_episodes,
                max_episodes_rendered=max_episodes_rendered,
                videos_dir=videos_dir,
                return_episode_data=False,
                start_seed=cfg.seed,
                max_parallel_tasks=cfg.env.max_parallel_tasks,
                recording_dir=recording_dir,
                env_features=cfg.env.features if cfg.eval.recording else None,
                recording_repo_id=cfg.eval.recording_repo_id,
                recording_private=cfg.eval.recording_private,
                max_episode_steps=cfg.eval.max_episode_steps,
            )
        info["tt_wall_s"] = time.perf_counter() - t0
        info["tt_engine"] = effective_engine
        info["tt_use_vision"] = use_tt_vision
        if attached_eng is not None and getattr(attached_eng, "last_timing_ms", None):
            info["tt_last_timing_ms"] = dict(attached_eng.last_timing_ms)

        descriptions = {
            f"{group}_{task_id}": env.latest.task[0]
            for group, tasks in envs.items()
            for task_id, env in tasks.items()
            if getattr(env, "latest", None) is not None
        }
        if descriptions:
            (out_dir / "task_descriptions.json").write_text(json.dumps(descriptions, indent=2))
        (out_dir / "eval_info.json").write_text(json.dumps(info, indent=2, default=str))
        return info
    finally:
        close_envs(envs)
        if attached_eng is not None and hasattr(attached_eng, "close"):
            attached_eng.close()
        if opened_ttml_mesh and ttml_mod is not None:
            ttml_mod.close_device_mesh()


def evaluate_policy_on_blackhole(
    *,
    policy_path: str | Path,
    env_type: str = "pusht",
    env_task: Optional[str] = None,
    env_task_ids: Optional[List[int]] = None,
    n_episodes: int = 4,
    batch_size: int = 1,
    max_episode_steps: Optional[int] = None,
    max_episodes_rendered: int = 1,
    seed: int = 1000,
    output_dir: str | Path = "outputs/tt_eval",
    rename_map: Optional[Dict[str, str]] = None,
    task_override: Optional[str] = None,
    engine: str = "auto",
    backend_spec: Optional[str] = None,
    use_tt_vision: bool = True,
    n_action_steps: Optional[int] = None,
    open_mesh: bool = True,
) -> Dict[str, Any]:
    """Run unmodified ``lerobot.scripts.lerobot_eval.eval_policy_all`` on Tenstorrent Blackhole."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    if env_type in ("libero", "aloha", "metaworld"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    videos_dir = out_dir / "videos" if max_episodes_rendered > 0 else None

    env_kwargs: Dict[str, Any] = {}
    if env_task is not None:
        env_kwargs["task"] = env_task
    if env_task_ids is not None:
        env_kwargs["task_ids"] = env_task_ids
    if max_episode_steps is not None:
        env_kwargs["episode_length"] = max_episode_steps
    env_cfg = make_env_config(env_type, **env_kwargs)
    envs = make_env(env_cfg, n_envs=batch_size, use_async_envs=False)

    first_env = next(env for tasks in envs.values() for env in tasks.values())
    descriptor = getattr(first_env, "descriptor", None)

    policy_cfg = load_policy_config_safe(str(policy_path))
    policy_cfg.pretrained_path = Path(policy_path) if Path(policy_path).exists() else str(policy_path)
    policy_cfg.device = "cpu"
    if n_action_steps is not None and hasattr(policy_cfg, "n_action_steps"):
        policy_cfg = replace(policy_cfg, n_action_steps=n_action_steps)

    policy_type = getattr(policy_cfg, "type", None)
    rtc_cfg = getattr(policy_cfg, "rtc_config", None)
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
    effective_rename_map = _resolve_effective_rename_map(rename_map, policy_path, descriptor=descriptor)

    env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
    if task_override is not None:
        from lerobot.processor import ProcessorStep, TransitionKey

        class _DefaultTaskStep(ProcessorStep):
            def __call__(self, transition):
                comp = dict(transition.get(TransitionKey.COMPLEMENTARY_DATA) or {})
                cur = comp.get("task")
                if not cur:
                    comp["task"] = task_override
                elif isinstance(cur, list) and all(not x for x in cur):
                    comp["task"] = [task_override] * len(cur)
                out = dict(transition)
                out[TransitionKey.COMPLEMENTARY_DATA] = comp
                return out

            def transform_features(self, features):
                return features

        env_preprocessor.steps.append(_DefaultTaskStep())

    opened_ttml_mesh = open_mesh and effective_engine != "megakernel"
    ttml_mod = None
    if opened_ttml_mesh:
        import ttml as ttml_mod

        ttml_mod.open_device_mesh(ttml_mod.Mesh((1, 1), ("tp", "dp")))

    attached_eng = None
    try:
        if is_mk_only:
            policy = load_megakernel_policy(
                policy_type,
                str(policy_path),
                config=policy_cfg,
                n_action_steps=n_action_steps,
            )
            attached_eng = policy
            preprocessor, postprocessor = make_identity_megakernel_processors(effective_rename_map)
            env_postprocessor = PolicyProcessorPipeline(steps=[])
        else:
            policy_cls = get_policy_class(policy_cfg.type)
            policy = policy_cls.from_pretrained(str(policy_path), config=policy_cfg)
            policy.to("cpu").eval()

            pre_overrides: Dict[str, Any] = {"device_processor": {"device": "cpu"}}
            if effective_rename_map:
                pre_overrides["rename_observations_processor"] = {"rename_map": effective_rename_map}

            preprocessor, postprocessor = make_pre_post_processors(
                policy_cfg=policy_cfg,
                pretrained_path=str(policy_path),
                preprocessor_overrides=pre_overrides,
            )
            if effective_engine == "megakernel":
                from tt_lerobot.serve.megakernel_adapter import attach_tt_megakernel

                attached_eng = attach_tt_megakernel(
                    policy,
                    weights_repo=str(policy_path),
                    backend_spec=backend_spec,
                )
            else:
                from tt_lerobot.serve.engines import attach_tt_inference

                attached_eng = attach_tt_inference(
                    policy,
                    engine=effective_engine,
                    backend_spec=backend_spec,
                    use_tt_vision=use_tt_vision,
                )

        t0 = time.perf_counter()
        info = eval_policy_all(
            envs=envs,
            policy=policy,
            env_preprocessor=env_preprocessor,
            env_postprocessor=env_postprocessor,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            n_episodes=n_episodes,
            max_episodes_rendered=max_episodes_rendered,
            videos_dir=videos_dir,
            start_seed=seed,
            max_episode_steps=max_episode_steps,
        )
        info["tt_wall_s"] = time.perf_counter() - t0
        info["tt_engine"] = effective_engine
        info["tt_use_vision"] = use_tt_vision
        if attached_eng is not None and getattr(attached_eng, "last_timing_ms", None):
            info["tt_last_timing_ms"] = dict(attached_eng.last_timing_ms)
        (out_dir / "eval_info.json").write_text(json.dumps(info, indent=2, default=str))
        return info
    finally:
        close_envs(envs)
        if attached_eng is not None and hasattr(attached_eng, "close"):
            attached_eng.close()
        if opened_ttml_mesh and ttml_mod is not None:
            ttml_mod.close_device_mesh()


_CLI_TT_OPTS: Dict[str, Any] = {}


@parser.wrap()
def _eval_upstream_cli(cfg: EvalPipelineConfig) -> None:
    logging.info(pformat(asdict(cfg)))
    info = eval_pipeline_on_blackhole(
        cfg,
        engine=_CLI_TT_OPTS.get("engine"),
        backend_spec=_CLI_TT_OPTS.get("backend_spec"),
        use_tt_vision=_CLI_TT_OPTS.get("use_tt_vision"),
    )
    print(json.dumps(info["overall"], indent=2), flush=True)


def _eval_legacy_cli() -> None:
    ap = argparse.ArgumentParser(description="Blackhole-accelerated LeRobot simulation evaluation")
    ap.add_argument("--policy_path", required=True)
    ap.add_argument("--env_type", default="pusht")
    ap.add_argument("--env_task", default=None)
    ap.add_argument("--env_task_ids", default=None, help="Comma-separated task IDs for multi-task suites (e.g. LIBERO '0,1')")
    ap.add_argument("--n_episodes", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--max_episode_steps", type=int, default=None)
    ap.add_argument("--max_episodes_rendered", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--output_dir", default="outputs/tt_eval")
    ap.add_argument("--rename_map", default=None, help="JSON dict, e.g. '{\"observation.image\":\"observation.images.camera1\"}'")
    ap.add_argument("--task", default=None, help="Default task string for envs without language instructions")
    ap.add_argument("--engine", choices=["auto", "ttml", "megakernel"], default="auto")
    ap.add_argument("--backend_spec", default=None, help="External megakernel 'pkg.mod:Class'")
    ap.add_argument("--no_tt_vision", action="store_true")
    ap.add_argument("--n_action_steps", type=int, default=None)
    args = ap.parse_args()

    rename_map = json.loads(args.rename_map) if args.rename_map else None
    env_task_ids = [int(x.strip()) for x in args.env_task_ids.split(",") if x.strip()] if args.env_task_ids else None
    info = evaluate_policy_on_blackhole(
        policy_path=args.policy_path,
        env_type=args.env_type,
        env_task=args.env_task,
        env_task_ids=env_task_ids,
        n_episodes=args.n_episodes,
        batch_size=args.batch_size,
        max_episode_steps=args.max_episode_steps,
        max_episodes_rendered=args.max_episodes_rendered,
        seed=args.seed,
        output_dir=args.output_dir,
        rename_map=rename_map,
        task_override=args.task,
        engine=args.engine,
        backend_spec=args.backend_spec,
        use_tt_vision=not args.no_tt_vision,
        n_action_steps=args.n_action_steps,
    )
    print(json.dumps(info["overall"], indent=2), flush=True)


def main() -> None:
    register_third_party_plugins()
    if _is_legacy_eval_cli(sys.argv[1:]):
        _eval_legacy_cli()
        return
    cleaned_args, tt_opts = _extract_tt_cli_flags(sys.argv[1:])
    _CLI_TT_OPTS.clear()
    _CLI_TT_OPTS.update(tt_opts)
    sys.argv = [sys.argv[0], *cleaned_args]
    _eval_upstream_cli()


if __name__ == "__main__":
    main()
