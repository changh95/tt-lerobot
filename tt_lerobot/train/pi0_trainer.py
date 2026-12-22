"""Standalone 1-chip / 4-chip DDP Trainer for ``PI0Policy`` on Tenstorrent Blackhole (``tt-lerobot-train-pi0``).

Trains ``PI0FlowMatchingTTML`` (PaliGemma-2B + Gemma-300M standard RMSNorm + state token +
concatenated ``action_time_mlp``) with optional VLM LoRA, RABC sample weighting, streaming
datasets, and exact checkpoint/resume. Exports standard ``PI0Policy`` checkpoints loadable by
unmodified ``lerobot`` or ``tt-lerobot-eval`` / ``tt-lerobot-policy-server``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import ttml
import ttnn

from lerobot.configs.types import FeatureType
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi0.configuration_pi0 import PI0Config
from lerobot.policies.pi0.modeling_pi0 import PI0Policy
from lerobot.processor import rename_stats
from lerobot.utils.constants import ACTION
from lerobot.utils.feature_utils import dataset_to_policy_features

from tt_lerobot.models.pi0_ttml import PI0FlowMatchingTTML, PI0TTMLConfig, extract_pi0_inputs
from tt_lerobot.models.siglip_ttnn import SigLIPVisionTTNN
from tt_lerobot.ops.losses import masked_mse_loss
from tt_lerobot.train.train_utils import (
    MetricsLogger,
    build_lerobot_dataset,
    build_rabc_weighter,
    load_training_state,
    make_infinite_dataloader,
    save_training_state,
)


@dataclass
class PI0TrainConfig:
    repo_id: str = "lerobot/pusht"
    policy_path: Optional[str] = None
    output_dir: str = "outputs/pi0_tt_train"
    chips: int = 1
    batch_size: int = 4
    grad_accum_steps: int = 1
    steps: int = 50
    lr: float = 1e-4
    min_lr: float = 1e-5
    warmup_steps: int = 5
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    lora_rank: int = 0
    lora_alpha: float = 16.0
    train_expert_only: bool = True
    use_tt_vision: bool = True
    streaming: bool = False
    episodes: Optional[List[int]] = None
    rabc_score_name: Optional[str] = None
    rabc_signal: Optional[str] = None
    rabc_kappa: float = 0.01
    rename_map: Optional[Dict[str, str]] = None
    save_freq: int = 0
    resume_from: Optional[str] = None
    log_interval: int = 5
    seed: int = 42


def _cosine_lr(step: int, total: int, base: float, min_lr: float, warmup: int) -> float:
    if warmup > 0 and step < warmup:
        return base * float(step + 1) / float(warmup)
    if total <= warmup:
        return base
    p = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
    return min_lr + (base - min_lr) * 0.5 * (1.0 + math.cos(math.pi * p))


def train_pi0(cfg: PI0TrainConfig) -> Dict[str, Any]:
    if cfg.batch_size % cfg.chips != 0:
        raise ValueError(f"batch_size ({cfg.batch_size}) must be divisible by chips ({cfg.chips})")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    ds_meta = LeRobotDatasetMetadata(cfg.repo_id)
    rename_map = dict(cfg.rename_map or {})
    ds_feats = dataset_to_policy_features(ds_meta.features)
    renamed_feats = {rename_map.get(k, k): v for k, v in ds_feats.items()}

    if cfg.policy_path:
        pt_policy = PI0Policy.from_pretrained(cfg.policy_path)
        pt_policy.config.device = "cpu"
        pt_policy.float()
    else:
        out_f = {k: v for k, v in renamed_feats.items() if v.type is FeatureType.ACTION}
        in_f = {k: v for k, v in renamed_feats.items() if k not in out_f}
        p_cfg = PI0Config(input_features=in_f, output_features=out_f, device="cpu", push_to_hub=False)
        pt_policy = PI0Policy(p_cfg).float()

    chunk = int(pt_policy.config.chunk_size)
    dt = {ACTION: [i / float(ds_meta.fps) for i in range(chunk)]}
    dataset = build_lerobot_dataset(
        cfg.repo_id,
        episodes=cfg.episodes,
        delta_timestamps=dt,
        streaming=cfg.streaming,
        seed=cfg.seed,
        total_episodes=ds_meta.total_episodes,
    )
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=pt_policy.config,
        pretrained_path=cfg.policy_path,
        dataset_stats=rename_stats(ds_meta.stats, rename_map),
        preprocessor_overrides={
            "device_processor": {"device": "cpu"},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )
    rabc = (
        build_rabc_weighter(dataset, cfg.rabc_score_name, signal_name=cfg.rabc_signal, chunk_size=chunk, kappa=cfg.rabc_kappa)
        if cfg.rabc_score_name
        else None
    )

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = MetricsLogger(jsonl_path=out_dir / "metrics.jsonl", run_name=out_dir.name)

    ttml.open_device_mesh(ttml.Mesh((1, cfg.chips), ("tp", "dp")))
    tt_vis = None
    orig_ei = None
    try:
        mesh = ttml.mesh()
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        dp_mapper = mesh.axis_mapper("dp", tdim=0) if cfg.chips > 1 else None
        loss_composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0) if cfg.chips > 1 else None

        if cfg.use_tt_vision:
            tt_vis = SigLIPVisionTTNN.from_pi05_policy(pt_policy, device=dev)
            orig_ei = pt_policy.model.paligemma_with_expert.embed_image
            pt_policy.model.paligemma_with_expert.embed_image = lambda _img, _tv=tt_vis, **kw: _tv(_img).to(dtype=_img.dtype)

        tt_cfg = PI0TTMLConfig.from_pi0_policy(
            pt_policy, train_expert_only=cfg.train_expert_only, include_vlm_layers=True
        )
        tt_model = PI0FlowMatchingTTML(tt_cfg)
        tt_model.load_from_pi0_policy(pt_policy)
        run_model = tt_model.inject_vlm_lora(rank=cfg.lora_rank, alpha=cfg.lora_alpha) if cfg.lora_rank > 0 else tt_model
        run_model.train()

        trainable = tt_model.trainable_parameters()
        opt = ttml.optimizers.AdamW(
            trainable,
            ttml.optimizers.AdamWConfig.make(
                lr=cfg.lr, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=cfg.weight_decay, stochastic_rounding=True
            ),
        )
        start_step = load_training_state(cfg.resume_from, trainable_params=trainable, optimizer=opt, rng=rng) if cfg.resume_from else 0
        loader_iter = make_infinite_dataloader(dataset, cfg.batch_size, streaming=cfg.streaming, num_workers=0)

        losses: List[float] = []
        t0 = time.perf_counter()
        eff_bs = cfg.batch_size * cfg.grad_accum_steps

        for step in range(start_step, cfg.steps):
            cur_lr = _cosine_lr(step, cfg.steps, cfg.lr, cfg.min_lr, cfg.warmup_steps)
            opt.set_lr(cur_lr)
            opt.zero_grad()
            step_loss = 0.0
            ts = time.perf_counter()
            for _ in range(cfg.grad_accum_steps):
                raw_b = next(loader_iter)
                sw_np = None
                if rabc is not None:
                    w_t, _ = rabc.compute_batch_weights(raw_b)
                    sw_np = w_t.cpu().numpy()
                proc_b = preprocessor(raw_b)
                inp = extract_pi0_inputs(pt_policy, proc_b, dp_mapper=dp_mapper, sample_weights=sw_np)
                v_pred = run_model(
                    state=inp["state"],
                    noisy_actions=inp["noisy_actions"],
                    time_emb_expanded=inp["time_emb_expanded"],
                    mask_suffix=inp["mask_suffix"],
                    cos_exp=inp["cos_exp"],
                    sin_exp=inp["sin_exp"],
                    prefix_embs=inp["prefix_embs"],
                    mask_prefix=inp["mask_prefix"],
                    cos_prefix=inp["cos_prefix"],
                    sin_prefix=inp["sin_prefix"],
                )
                loss = masked_mse_loss(v_pred, inp["target_velocity"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
                loss_bwd = loss if cfg.grad_accum_steps == 1 else ttml.ops.binary.mul(loss, 1.0 / float(cfg.grad_accum_steps))
                loss_bwd.backward(False)
                ttml.autograd.AutoContext.get_instance().reset_graph()
                if loss_composer is not None:
                    step_loss += float(np.mean(loss.to_numpy(ttnn.DataType.FLOAT32, composer=loss_composer).reshape(-1)))
                else:
                    step_loss += float(loss.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])

            if cfg.chips > 1:
                ttml.sync_gradients(trainable)
            if cfg.grad_clip_norm > 0:
                ttml.core.clip_grad_norm(trainable, cfg.grad_clip_norm)
            opt.step()

            dt_s = time.perf_counter() - ts
            lv = step_loss / float(cfg.grad_accum_steps)
            losses.append(lv)
            logger.log(step + 1, {"loss": lv, "lr": cur_lr, "wall_ms": dt_s * 1000.0, "samples_per_sec": eff_bs / max(dt_s, 1e-9)})
            if step == start_step or (step + 1) % cfg.log_interval == 0 or step == cfg.steps - 1:
                print(f"[pi0 step {step+1:5d}/{cfg.steps}] loss={lv:.4f} lr={cur_lr:.2e} wall={dt_s*1000:.1f}ms")
            if cfg.save_freq > 0 and (step + 1) % cfg.save_freq == 0 and (step + 1) < cfg.steps:
                save_training_state(out_dir / f"ckpt_{step+1:06d}", step=step + 1, trainable_params=trainable, optimizer=opt, chips=cfg.chips, rng=rng)

        exp_dir = out_dir / "pretrained_model"
        exp_dir.mkdir(parents=True, exist_ok=True)
        tt_model.export_to_pi0_policy(pt_policy)
        pt_policy.save_pretrained(exp_dir)
        preprocessor.save_pretrained(exp_dir)
        postprocessor.save_pretrained(exp_dir)
        save_training_state(out_dir, step=cfg.steps, trainable_params=trainable, optimizer=opt, chips=cfg.chips, rng=rng)

        summary = {
            "policy_type": "pi0",
            "chips": cfg.chips,
            "completed_steps": cfg.steps,
            "initial_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None,
            "total_wall_s": time.perf_counter() - t0,
        }
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
        return summary
    finally:
        logger.close()
        if orig_ei is not None:
            pt_policy.model.paligemma_with_expert.embed_image = orig_ei
        if tt_vis is not None:
            tt_vis.deallocate()
        ttml.close_device_mesh()


def main() -> None:
    p = argparse.ArgumentParser(description="Blackhole TTML trainer for PI0Policy")
    p.add_argument("--repo_id", default="lerobot/pusht")
    p.add_argument("--policy_path", default=None)
    p.add_argument("--output_dir", default="outputs/pi0_tt_train")
    p.add_argument("--chips", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora_rank", type=int, default=0)
    p.add_argument("--lora_alpha", type=float, default=16.0)
    p.add_argument("--streaming", action="store_true")
    p.add_argument("--no_tt_vision", action="store_true")
    p.add_argument("--episodes", default=None)
    p.add_argument("--rename_map", default=None)
    p.add_argument("--rabc_score_name", default=None)
    p.add_argument("--rabc_signal", default=None)
    p.add_argument("--rabc_kappa", type=float, default=0.01)
    p.add_argument("--save_freq", type=int, default=0)
    p.add_argument("--resume_from", default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    eps = [int(x) for x in args.episodes.split(",") if x.strip()] if args.episodes else None
    rmap = json.loads(args.rename_map) if args.rename_map else None
    res = train_pi0(
        PI0TrainConfig(
            repo_id=args.repo_id,
            policy_path=args.policy_path,
            output_dir=args.output_dir,
            chips=args.chips,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            steps=args.steps,
            lr=args.lr,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            streaming=args.streaming,
            use_tt_vision=not args.no_tt_vision,
            episodes=eps,
            rename_map=rmap,
            rabc_score_name=args.rabc_score_name,
            rabc_signal=args.rabc_signal,
            rabc_kappa=args.rabc_kappa,
            save_freq=args.save_freq,
            resume_from=args.resume_from,
            seed=args.seed,
        )
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
