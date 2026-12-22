"""Blackhole-accelerated simulation evaluation CLI (``tt-lerobot-eval``).

Drop-in Blackhole wrapper around unmodified upstream ``lerobot.scripts.lerobot_eval.eval_policy_all``:
  1. Opens a single Blackhole ``ttml`` mesh device (``1x1``).
  2. Loads any SmolVLA or π0.5 checkpoint and attaches ``attach_tt_inference(policy)``
     (on-device Blackhole ``ttnn`` SigLIP + ``ttml`` VLM KV-cache + Action Expert Euler,
     or an external ``changh95/tt-pi-0.5`` megakernel via ``--engine=megakernel``).
  3. Runs unmodified ``eval_policy_all`` on any LeRobot gym environment (``pusht``,
     ``aloha``, ``libero``, ``metaworld``, ...), recording rollout videos & ``eval_info.json``.

Example:
  source scripts/tt_env.sh 1chip 0
  SDL_VIDEODRIVER=dummy tt-lerobot-eval \\
      --policy_path outputs/smolvla_pusht_4chip/pretrained_model \\
      --env_type pusht --n_episodes 4 --max_episode_steps 100 \\
      --max_episodes_rendered 2 --output_dir outputs/eval_pusht
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import ttml

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.factory import make_env, make_env_config, make_env_pre_post_processors
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.scripts.lerobot_eval import eval_policy_all
from lerobot.utils.io_utils import write_video

from tt_lerobot.serve.engines import attach_tt_inference
from tt_lerobot.serve.tt_pi05_adapter import resolve_effective_engine


def evaluate_policy_on_blackhole(
    *,
    policy_path: str | Path,
    env_type: str = "pusht",
    env_task: str | None = None,
    env_task_ids: list[int] | None = None,
    n_episodes: int = 4,
    batch_size: int = 1,
    max_episode_steps: int | None = None,
    max_episodes_rendered: int = 1,
    seed: int = 1000,
    output_dir: str | Path = "outputs/tt_eval",
    rename_map: dict[str, str] | None = None,
    task_override: str | None = None,
    engine: str = "auto",
    backend_spec: str | None = None,
    use_tt_vision: bool = True,
    n_action_steps: int | None = None,
    open_mesh: bool = True,
) -> dict[str, Any]:
    """Run unmodified ``lerobot.scripts.lerobot_eval.eval_policy_all`` on Tenstorrent Blackhole."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    if env_type in ("libero", "aloha", "metaworld"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    videos_dir = out_dir / "videos" if max_episodes_rendered > 0 else None

    env_kwargs: dict[str, Any] = {}
    if env_task is not None:
        env_kwargs["task"] = env_task
    if env_task_ids is not None:
        env_kwargs["task_ids"] = env_task_ids
    if max_episode_steps is not None:
        env_kwargs["episode_length"] = max_episode_steps
    env_cfg = make_env_config(env_type, **env_kwargs)
    envs = make_env(env_cfg, n_envs=batch_size, use_async_envs=False)

    policy_cfg = PreTrainedConfig.from_pretrained(str(policy_path))
    policy_cfg.pretrained_path = Path(policy_path) if Path(policy_path).exists() else str(policy_path)
    policy_cfg.device = "cpu"
    if n_action_steps is not None and hasattr(policy_cfg, "n_action_steps"):
        policy_cfg = replace(policy_cfg, n_action_steps=n_action_steps)

    rtc_cfg = getattr(policy_cfg, "rtc_config", None)
    rtc_trained = bool(rtc_cfg is not None and getattr(rtc_cfg, "enabled", False) and getattr(rtc_cfg, "mode", None) == "trained")
    effective_engine = resolve_effective_engine(
        getattr(policy_cfg, "type", None),
        engine,
        rtc_trained=rtc_trained,
        backend_spec=backend_spec,
    )

    policy_cls = get_policy_class(policy_cfg.type)
    policy = policy_cls.from_pretrained(str(policy_path), config=policy_cfg)
    policy.to("cpu").eval()

    pre_overrides: dict[str, Any] = {"device_processor": {"device": "cpu"}}
    if rename_map:
        pre_overrides["rename_observations_processor"] = {"rename_map": rename_map}

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=str(policy_path),
        preprocessor_overrides=pre_overrides,
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)

    # Inject a default language task string if the gym env (e.g. PushT) emits empty `task`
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
    if opened_ttml_mesh:
        ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
    attached_eng = None
    try:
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
        (out_dir / "eval_info.json").write_text(json.dumps(info, indent=2, default=str))
        return info
    finally:
        for suite in envs.values():
            for vec_env in suite.values():
                vec_env.close()
        if attached_eng is not None and hasattr(attached_eng, "close"):
            attached_eng.close()
        if opened_ttml_mesh:
            ttml.close_device_mesh()


def main() -> None:
    parser = argparse.ArgumentParser(description="Blackhole-accelerated LeRobot simulation evaluation")
    parser.add_argument("--policy_path", required=True)
    parser.add_argument("--env_type", default="pusht")
    parser.add_argument("--env_task", default=None)
    parser.add_argument("--env_task_ids", default=None, help="Comma-separated task IDs for multi-task suites (e.g. LIBERO '0,1')")
    parser.add_argument("--n_episodes", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_episode_steps", type=int, default=None)
    parser.add_argument("--max_episodes_rendered", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--output_dir", default="outputs/tt_eval")
    parser.add_argument("--rename_map", default=None, help="JSON dict, e.g. '{\"observation.image\":\"observation.images.camera1\"}'")
    parser.add_argument("--task", default=None, help="Default task string for envs without language instructions")
    parser.add_argument("--engine", choices=["auto", "ttml", "megakernel"], default="auto")
    parser.add_argument("--backend_spec", default=None, help="External megakernel 'pkg.mod:Class'")
    parser.add_argument("--no_tt_vision", action="store_true")
    parser.add_argument("--n_action_steps", type=int, default=None)
    args = parser.parse_args()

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


if __name__ == "__main__":
    main()
