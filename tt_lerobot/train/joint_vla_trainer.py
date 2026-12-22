"""Joint System 2 (Text CE) + System 1 (Flow Action) VLA Trainer on Blackhole (``tt-lerobot-train-joint``).

Trains ``JointTextActionVLATTML`` on Tenstorrent Blackhole using real ``LeRobotDataset``
batches combining:
  - **System 2 language targets** (from ``lerobot-annotate`` columns such as ``subtask`` or
    dataset ``task`` strings, tokenized into next-token cross-entropy targets over the VLM prefix)
  - **System 1 continuous actions** (flow-matching velocity MSE on the Gemma-300M AdaRMS Expert)
  - Optional **Knowledge Insulation** (``--knowledge_insulation``) so flow gradients never
    distort System 2 VLM language representations while Text CE still updates the VLM!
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
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.processor import rename_stats
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from lerobot.utils.feature_utils import dataset_to_policy_features

from tt_lerobot.models.joint_vla_ttml import JointTextActionVLATTML, JointVLATTMLConfig
from tt_lerobot.models.pi05_ttml import PI05TTMLConfig, extract_pi05_inputs
from tt_lerobot.models.siglip_ttnn import SigLIPVisionTTNN
from tt_lerobot.train.train_utils import (
    MetricsLogger,
    build_lerobot_dataset,
    make_infinite_dataloader,
    save_training_state,
)


@dataclass
class JointVLATrainConfig:
    repo_id: str = "lerobot/pusht"
    policy_path: Optional[str] = None
    output_dir: str = "outputs/joint_vla_tt_train"
    chips: int = 1
    batch_size: int = 4
    steps: int = 20
    lr: float = 5e-5
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    flow_loss_weight: float = 1.0
    text_loss_weight: float = 0.5
    knowledge_insulation: bool = True
    fsdp: bool = False
    memory_efficient_runner: bool = False
    text_column: Optional[str] = None  # e.g. "subtask" from lerobot-annotate; defaults to "task"
    episodes: Optional[List[int]] = None
    rename_map: Optional[Dict[str, str]] = None
    use_tt_vision: bool = True
    log_interval: int = 5
    seed: int = 42


def _extract_shifted_text_targets(
    batch: Dict[str, torch.Tensor],
    prefix_seq_len: int,
    *,
    dp_mapper: Any,
    dp_size: int,
) -> tuple[int, int, ttml.autograd.Tensor, ttml.autograd.Tensor, float]:
    """Build shifted next-token CE targets over the language suffix of the PaliGemma prefix."""
    lang_tokens = batch[OBS_LANGUAGE_TOKENS].long().cpu().numpy()  # [B, L]
    lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK].bool().cpu().numpy()  # [B, L]
    B, L = lang_tokens.shape
    text_start = prefix_seq_len - L
    # Next-token prediction over positions [0 .. L-2] predicting tokens [1 .. L-1]
    span = max(1, L - 1)
    targets = np.zeros((B, span), dtype=np.uint32)
    mask = np.zeros((B, 1, span, 1), dtype=np.float32)
    if L > 1:
        valid = lang_masks[:, :-1] & lang_masks[:, 1:]
        targets = np.where(valid, lang_tokens[:, 1:], 0).astype(np.uint32)
        mask[:, 0, :, 0] = valid.astype(np.float32)

    valid_per_shard = max(1.0, float(mask.sum()) / float(dp_size))
    targets_tt = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(targets), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, dp_mapper
    )
    mask_tt = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(mask), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper
    )
    return text_start, text_start + span, targets_tt, mask_tt, valid_per_shard


def train_joint_vla(cfg: JointVLATrainConfig) -> Dict[str, Any]:
    if cfg.batch_size % cfg.chips != 0:
        raise ValueError(f"batch_size ({cfg.batch_size}) must be divisible by chips ({cfg.chips})")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    ds_meta = LeRobotDatasetMetadata(cfg.repo_id)
    rename_map = dict(cfg.rename_map or {})
    ds_feats = dataset_to_policy_features(ds_meta.features)
    renamed_feats = {rename_map.get(k, k): v for k, v in ds_feats.items()}

    if cfg.policy_path:
        pt_policy = PI05Policy.from_pretrained(cfg.policy_path)
        pt_policy.config.device = "cpu"
        pt_policy.float()
    else:
        out_f = {k: v for k, v in renamed_feats.items() if v.type is FeatureType.ACTION}
        in_f = {k: v for k, v in renamed_feats.items() if k not in out_f}
        p_cfg = PI05Config(input_features=in_f, output_features=out_f, device="cpu", push_to_hub=False)
        pt_policy = PI05Policy(p_cfg).float()

    chunk = int(pt_policy.config.chunk_size)
    dt = {ACTION: [i / float(ds_meta.fps) for i in range(chunk)]}
    dataset = build_lerobot_dataset(cfg.repo_id, episodes=cfg.episodes, delta_timestamps=dt, seed=cfg.seed)

    stats = rename_stats(ds_meta.stats, rename_map)
    for k in (ACTION, "observation.state"):
        if k in stats and "q01" not in stats[k] and "min" in stats[k]:
            stats[k] = dict(stats[k], q01=stats[k]["min"], q99=stats[k]["max"])

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=pt_policy.config,
        pretrained_path=cfg.policy_path,
        dataset_stats=stats,
        preprocessor_overrides={
            "device_processor": {"device": "cpu"},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = MetricsLogger(jsonl_path=out_dir / "metrics.jsonl", run_name=out_dir.name)

    data_axis = "fsdp" if cfg.fsdp else "dp"
    ttml.open_device_mesh(ttml.Mesh((1, cfg.chips), ("tp", data_axis)))
    tt_vis = None
    orig_ei = None
    try:
        mesh = ttml.mesh()
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        dp_mapper = mesh.axis_mapper(data_axis, tdim=0) if cfg.chips > 1 else None
        loss_composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0) if cfg.chips > 1 else None

        if cfg.use_tt_vision:
            tt_vis = SigLIPVisionTTNN.from_pi05_policy(pt_policy, device=dev)
            orig_ei = pt_policy.model.paligemma_with_expert.embed_image
            pt_policy.model.paligemma_with_expert.embed_image = lambda _img, _tv=tt_vis, **kw: _tv(_img).to(dtype=_img.dtype)

        p_tt_cfg = PI05TTMLConfig.from_pi05_policy(
            pt_policy,
            train_expert_only=False,
            include_vlm_layers=True,
            knowledge_insulation=cfg.knowledge_insulation,
            runner_type="memory_efficient" if cfg.memory_efficient_runner else "default",
        )
        vocab_size = int(pt_policy.model.paligemma_with_expert.paligemma.lm_head.out_features)
        j_cfg = JointVLATTMLConfig(
            pi05=p_tt_cfg,
            vocab_size=vocab_size,
            flow_loss_weight=cfg.flow_loss_weight,
            text_loss_weight=cfg.text_loss_weight,
        )
        tt_model = JointTextActionVLATTML(j_cfg)
        tt_model.load_from_fineart_or_pi05_policy(pt_policy)
        if cfg.fsdp:
            tt_model.apply_fsdp(mesh_axis="fsdp", reshard_after_forward=True)
        tt_model.train()

        trainable = tt_model.trainable_parameters()
        opt = ttml.optimizers.AdamW(
            trainable,
            ttml.optimizers.AdamWConfig.make(
                lr=cfg.lr, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=cfg.weight_decay, stochastic_rounding=True
            ),
        )
        loader_iter = make_infinite_dataloader(dataset, cfg.batch_size, num_workers=0)

        history: List[Dict[str, float]] = []
        t0 = time.perf_counter()

        def _read(t: ttml.autograd.Tensor) -> float:
            if loss_composer is not None:
                return float(np.mean(t.to_numpy(ttnn.DataType.FLOAT32, composer=loss_composer).reshape(-1)))
            return float(t.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])

        for step in range(cfg.steps):
            raw_b = next(loader_iter)
            if cfg.text_column and cfg.text_column in raw_b:
                raw_b["task"] = raw_b[cfg.text_column]
            proc_b = preprocessor(raw_b)
            inp = extract_pi05_inputs(pt_policy, proc_b, dp_mapper=dp_mapper)

            prefix_seq_len = int(inp["prefix_embs"].shape()[2])
            t_start, t_end, t_targets, t_mask, t_valid = _extract_shifted_text_targets(
                proc_b, prefix_seq_len, dp_mapper=dp_mapper, dp_size=cfg.chips
            )

            opt.zero_grad()
            ts = time.perf_counter()
            v_pred, logits = tt_model.forward_joint(
                noisy_actions=inp["noisy_actions"],
                time_emb_sin=inp["time_emb_sin"],
                mask_action=inp["mask_action"],
                cos_exp=inp["cos_exp"],
                sin_exp=inp["sin_exp"],
                prefix_embs=inp["prefix_embs"],
                mask_prefix=inp["mask_prefix"],
                cos_prefix=inp["cos_prefix"],
                sin_prefix=inp["sin_prefix"],
                text_slice_start=t_start,
                text_slice_end=t_end,
            )
            tot, fl, tl = tt_model.compute_joint_loss(
                v_pred,
                inp["target_velocity"],
                inp["loss_mask"],
                inp["valid_count_per_shard"],
                logits,
                t_targets,
                t_mask,
                t_valid,
            )
            tot.backward(False)
            ttml.autograd.AutoContext.get_instance().reset_graph()
            if cfg.chips > 1:
                ttml.sync_gradients(trainable)
            if cfg.grad_clip_norm > 0:
                ttml.core.clip_grad_norm(trainable, cfg.grad_clip_norm)
            opt.step()

            dt_s = time.perf_counter() - ts
            rec = {"loss": _read(tot), "flow_loss": _read(fl), "text_loss": _read(tl), "wall_ms": dt_s * 1000.0}
            history.append(rec)
            logger.log(step + 1, rec)
            if step == 0 or (step + 1) % cfg.log_interval == 0 or step == cfg.steps - 1:
                print(
                    f"[joint-vla step {step+1:5d}/{cfg.steps}] total={rec['loss']:.4f} "
                    f"flow={rec['flow_loss']:.4f} text_ce={rec['text_loss']:.4f} wall={rec['wall_ms']:.1f}ms"
                )

        exp_dir = out_dir / "pretrained_model"
        exp_dir.mkdir(parents=True, exist_ok=True)
        tt_model.export_vlm_head_to_policy(pt_policy)
        pt_policy.save_pretrained(exp_dir)
        preprocessor.save_pretrained(exp_dir)
        postprocessor.save_pretrained(exp_dir)
        save_training_state(out_dir, step=cfg.steps, trainable_params=trainable, optimizer=opt, chips=cfg.chips)

        summary = {
            "policy_type": "joint_text_action_vla",
            "knowledge_insulation": cfg.knowledge_insulation,
            "chips": cfg.chips,
            "fsdp": cfg.fsdp,
            "completed_steps": cfg.steps,
            "initial": history[0] if history else None,
            "final": history[-1] if history else None,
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
    p = argparse.ArgumentParser(description="Joint System 2 (Text CE) + System 1 (Flow Action) VLA trainer on Blackhole")
    p.add_argument("--repo_id", default="lerobot/pusht")
    p.add_argument("--policy_path", default=None)
    p.add_argument("--output_dir", default="outputs/joint_vla_tt_train")
    p.add_argument("--chips", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--flow_loss_weight", type=float, default=1.0)
    p.add_argument("--text_loss_weight", type=float, default=0.5)
    p.add_argument("--no_knowledge_insulation", action="store_true")
    p.add_argument("--fsdp", action="store_true")
    p.add_argument("--memory_efficient_runner", action="store_true")
    p.add_argument("--text_column", default=None, help="Dataset text column (e.g. 'subtask' from lerobot-annotate)")
    p.add_argument("--episodes", default=None)
    p.add_argument("--rename_map", default=None)
    p.add_argument("--no_tt_vision", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    eps = [int(x) for x in args.episodes.split(",") if x.strip()] if args.episodes else None
    rmap = json.loads(args.rename_map) if args.rename_map else None
    res = train_joint_vla(
        JointVLATrainConfig(
            repo_id=args.repo_id,
            policy_path=args.policy_path,
            output_dir=args.output_dir,
            chips=args.chips,
            batch_size=args.batch_size,
            steps=args.steps,
            lr=args.lr,
            flow_loss_weight=args.flow_loss_weight,
            text_loss_weight=args.text_loss_weight,
            knowledge_insulation=not args.no_knowledge_insulation,
            fsdp=args.fsdp,
            memory_efficient_runner=args.memory_efficient_runner,
            text_column=args.text_column,
            episodes=eps,
            rename_map=rmap,
            use_tt_vision=not args.no_tt_vision,
            seed=args.seed,
        )
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
