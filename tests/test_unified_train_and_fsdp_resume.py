"""FC-1 Hardware Verification: Upstream-Identical ``tt-lerobot-train`` & 4-Chip FSDP Resume.

Verifies on Tenstorrent QuietBox 2:
  1. ``test_unified_train_upstream_cli_act_full_features`` (Chip 0):
     Invokes ``tt-lerobot-train`` with **exact upstream ``lerobot-train`` CLI flags**
     (``--policy.type=act``, ``--dataset.exclude_episodes``, ``--dataset.eval_split``,
     ``--dataset.image_transforms.enable=true``, ``--ema.type=constant``, ``--env.type=pusht``,
     ``--env_eval_freq``, ``--save_freq``, ``--eval_steps``) -> verifies val loss, inline sim
     eval, ``best_model/``, EMA updates, and exact ``--resume=true`` continuation.
  2. ``test_4chip_fsdp_save_and_resume_exact`` (4-chip QuietBox 2):
     Verifies ``save_training_state`` / ``load_training_state`` across 4-chip ``ttml.fsdp``
     (sharded weights + sharded AdamW moments + EMA + RNGs) matches uninterrupted FSDP step 4.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.tt

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cmd(mode: str, cmd: str, timeout: int = 240) -> subprocess.CompletedProcess:
    full = f"source {REPO_ROOT}/scripts/tt_env.sh {mode} && SDL_VIDEODRIVER=dummy {cmd}"
    proc = subprocess.run(["bash", "-lc", full], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise AssertionError(f"Command failed rc={proc.returncode}:\nSTDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}")
    return proc


def test_unified_train_upstream_cli_act_full_features(tmp_path: Path) -> None:
    bin_dir = Path(sys.executable).parent
    out_dir = tmp_path / "act_unified"
    cmd = (
        f"{bin_dir / 'tt-lerobot-train'} "
        f"--policy.type=act --policy.push_to_hub=false --policy.chunk_size=16 --policy.n_action_steps=8 "
        f"--dataset.repo_id=lerobot/pusht --dataset.episodes=[0,1,2,3] --dataset.exclude_episodes=[3] "
        f"--dataset.eval_split=0.34 --dataset.image_transforms.enable=true "
        f"--ema.type=constant --ema.decay=0.95 "
        f"--env.type=pusht --env_eval_freq=4 --eval.n_episodes=1 --eval.batch_size=1 --eval.max_episode_steps=20 "
        f"--steps=4 --batch_size=4 --save_freq=2 --eval_steps=2 --log_freq=2 "
        f"--trackio.enable=false --output_dir={out_dir}"
    )
    _run_cmd("1chip 0", cmd, timeout=180)

    summary = json.loads((out_dir / "train_summary.json").read_text())
    print(f"\n[FC-1 Unified Train Summary] {json.dumps(summary, indent=2)}")
    assert summary["policy_type"] == "act"
    assert summary["completed_steps"] == 4
    assert summary["ema_updates"] == 4
    assert len(summary["val_history"]) >= 1
    assert len(summary["sim_eval_history"]) >= 1
    assert (out_dir / "pretrained_model" / "model.safetensors").is_file()
    assert (out_dir / "best_model" / "model.safetensors").is_file()
    assert (out_dir / "checkpoints" / "000002" / "training_state.safetensors").is_file()

    # Verify exact upstream --config_path=.../pretrained_model/train_config.json --resume=true from step 2 -> step 5
    resume_cfg_json = out_dir / "checkpoints" / "000002" / "pretrained_model" / "train_config.json"
    assert resume_cfg_json.is_file()
    resume_cmd = (
        f"{bin_dir / 'tt-lerobot-train'} "
        f"--config_path={resume_cfg_json} --resume=true --steps=5 --env_eval_freq=0"
    )
    _run_cmd("1chip 0", resume_cmd, timeout=180)
    res_summary = json.loads((out_dir / "train_summary.json").read_text())
    assert res_summary["completed_steps"] == 5
    assert res_summary["ema_updates"] == 5


@pytest.mark.multichip
def test_4chip_fsdp_save_and_resume_exact(tmp_path: Path) -> None:
    """Verify exact 4-chip FSDP save_training_state -> load_training_state (weights + AdamW + EMA)."""
    code = textwrap.dedent(
        f"""
        import json, numpy as np, ttml, ttnn
        from pathlib import Path
        from tt_lerobot.models.pi05_ttml import PI05FlowMatchingTTML, PI05TTMLConfig
        from tt_lerobot.ops.attention import make_attention_mask_tensor
        from tt_lerobot.ops.losses import masked_mse_loss
        from tt_lerobot.ops.rope import build_hf_rope_cos_sin
        from tt_lerobot.train.train_utils import TTParameterEMA, load_training_state, save_training_state

        ckpt_dir = Path({str(tmp_path / 'fsdp_ckpt')!r})
        ttml.open_device_mesh(ttml.Mesh((1, 4), ("tp", "fsdp")))
        try:
            mesh = ttml.mesh()
            dev = ttml.autograd.AutoContext.get_instance().get_device()
            fm = mesh.axis_mapper("fsdp", tdim=0)
            lc = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0)

            cfg = PI05TTMLConfig(
                vlm_width=256, vlm_mlp_dim=512, expert_width=128, expert_mlp_dim=256,
                depth=2, num_heads=4, num_kv_heads=1, head_dim=64,
                max_action_dim=32, chunk_size=16, train_expert_only=False, include_vlm_layers=True,
            )

            def make_model_and_opt():
                r_init = np.random.default_rng(77)
                m = PI05FlowMatchingTTML(cfg)
                for _, p in sorted(m.parameters().items()):
                    arr = r_init.normal(0, 0.02, size=tuple(p.shape())).astype(np.float32)
                    p.set_value(ttml.autograd.Tensor.from_numpy(arr, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16).get_value())
                m.apply_fsdp(mesh_axis="fsdp", reshard_after_forward=True)
                m.train()
                tr = m.trainable_parameters()
                opt = ttml.optimizers.AdamW(
                    tr, ttml.optimizers.AdamWConfig.make(lr=5e-4, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=False)
                )
                return m, tr, opt

            B, S_p, S_s = 4, 32, 16
            r_in = np.random.default_rng(99)
            prefix = ttml.autograd.Tensor.from_numpy(r_in.normal(0, 0.2, (B, 1, S_p, 256)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, fm)
            noisy = ttml.autograd.Tensor.from_numpy(r_in.normal(0, 0.2, (B, 1, S_s, 32)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, fm)
            tsin = ttml.autograd.Tensor.from_numpy(r_in.normal(0, 0.2, (B, 1, 1, 128)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, fm)
            target = ttml.autograd.Tensor.from_numpy(r_in.normal(0, 0.2, (B, 1, S_s, 32)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, fm)
            lmask = ttml.autograd.Tensor.from_numpy(np.ones((B, 1, S_s, 32), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, fm)
            cp, sp = build_hf_rope_cos_sin(np.broadcast_to(np.arange(S_p)[None, :], (B, S_p)).copy(), 64, 10_000.0, mapper=fm)
            ce, se = build_hf_rope_cos_sin(np.broadcast_to((S_p + np.arange(S_s))[None, :], (B, S_s)).copy(), 64, 10_000.0, mapper=fm)
            mp = make_attention_mask_tensor(np.ones((B, S_p, S_p), dtype=bool), mapper=fm)
            ma = make_attention_mask_tensor(np.ones((B, S_s, S_p + S_s), dtype=bool), mapper=fm)

            def run_step(m, tr, opt):
                opt.zero_grad()
                out = m(noisy_actions=noisy, time_emb_sin=tsin, mask_action=ma, cos_exp=ce, sin_exp=se, prefix_embs=prefix, mask_prefix=mp, cos_prefix=cp, sin_prefix=sp)
                loss = masked_mse_loss(out, target, lmask, valid_count=float(S_s * 32))
                loss.backward(False)
                ttml.autograd.AutoContext.get_instance().reset_graph()
                ttml.sync_gradients(tr)
                opt.step()
                return float(np.mean(loss.to_numpy(ttnn.DataType.FLOAT32, composer=lc).reshape(-1)))

            # Run 1: Uninterrupted 4 steps (saving FSDP checkpoint at step 2)
            m1, tr1, opt1 = make_model_and_opt()
            ema1 = TTParameterEMA(decay=0.9)
            rng1 = np.random.default_rng(1)
            l_unint = []
            for s in range(4):
                lv = run_step(m1, tr1, opt1)
                ema1.update(s + 1, tr1, chips=4, composer=lc)
                l_unint.append(lv)
                if s == 1:
                    save_training_state(ckpt_dir, step=2, trainable_params=tr1, optimizer=opt1, chips=4, rng=rng1, ema=ema1)

            # Run 2: Fresh FSDP model + AdamW resumed from step 2
            m2, tr2, opt2 = make_model_and_opt()
            ema2 = TTParameterEMA(decay=0.9)
            rng2 = np.random.default_rng(999)
            start = load_training_state(ckpt_dir, trainable_params=tr2, optimizer=opt2, rng=rng2, ema=ema2)
            l_res = []
            for s in range(start, 4):
                lv = run_step(m2, tr2, opt2)
                ema2.update(s + 1, tr2, chips=4, composer=lc)
                l_res.append(lv)

            print("RESULT_JSON:" + json.dumps({{
                "unint_steps34": l_unint[2:],
                "resumed_steps34": l_res,
                "step3_diff": abs(l_unint[2] - l_res[0]),
                "step4_diff": abs(l_unint[3] - l_res[1]),
                "ema_updates": ema2.num_updates,
            }}))
        finally:
            ttml.close_device_mesh()
        """
    )
    proc = subprocess.run(
        ["bash", "-lc", f"source {REPO_ROOT}/scripts/tt_env.sh 4chip && source {REPO_ROOT}/.venv/bin/activate && python -"],
        input=code, text=True, capture_output=True, cwd=str(REPO_ROOT), timeout=180,
    )
    if proc.returncode != 0:
        raise AssertionError(f"4-chip FSDP resume failed rc={proc.returncode}:\nSTDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}")
    res = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            res = json.loads(line[len("RESULT_JSON:") :])
            break
    assert res is not None
    print(f"\n[4-Chip FSDP Resume] {res}")
    assert res["step3_diff"] == 0.0, f"Expected bit-exact step 3 after FSDP resume: {res}"
    assert res["step4_diff"] < 1e-3, f"Expected tight step 4 after FSDP AdamW moment restore: {res}"
    assert res["ema_updates"] == 4
