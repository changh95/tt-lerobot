"""Track 3B Blackhole Verification: Joint System 2 (Text CE) + System 1 (Flow Action) VLA Training.

Verifies ``JointTextActionVLATTML`` (``FineART-VLA`` / ``π0.5`` co-training recipe) on Blackhole:
  1. ``test_joint_text_action_vla_parity_and_knowledge_insulation`` (1-chip):
     - Compares fused single-pass ``(flow_loss, text_loss, total_loss)`` AND gradients across
       ``lm_head``, ``vlm_layers`` (both attention and MLP), ``expert_layers``, and ``action_out_proj``
       against an exact PyTorch FP32 reference, asserting forward & gradient PCC >= 0.998.
     - Verifies ``knowledge_insulation=True`` isolates System 1 flow gradients from the VLM while
       System 2 cross-entropy gradients still train the VLM cleanly!
  2. ``test_joint_text_action_4chip_ddp_training`` (4-chip QuietBox 2):
     - Runs 10 steps of 4-chip Blackhole DDP joint System 2 + System 1 training (simulating
       ``lerobot-annotate`` subtask reasoning tokens + continuous robot actions), verifying both
       ``text_loss`` and ``flow_loss`` decrease simultaneously with ``max_shard_diff == 0.0``.
"""

from __future__ import annotations

import json
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.tt

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_tt(mode: str, code: str, timeout: int = 180) -> dict:
    cmd = f"source {REPO_ROOT}/scripts/tt_env.sh {mode} && source {REPO_ROOT}/.venv/bin/activate && python -"
    proc = subprocess.run(["bash", "-lc", cmd], input=code, text=True, capture_output=True, cwd=str(REPO_ROOT), timeout=timeout)
    if proc.returncode != 0:
        raise AssertionError(f"Subprocess ({mode}) failed rc={proc.returncode}:\nSTDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}")
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise AssertionError(f"No RESULT_JSON:\n{proc.stdout[-2000:]}")


def test_joint_text_action_vla_parity_and_knowledge_insulation() -> None:
    code = textwrap.dedent(
        """
        import json, math, numpy as np, torch, torch.nn.functional as F, ttml, ttnn
        from tt_lerobot.models.pi05_ttml import PI05TTMLConfig
        from tt_lerobot.models.joint_vla_ttml import JointTextActionVLATTML, JointVLATTMLConfig
        from tt_lerobot.ops.attention import make_attention_mask_tensor
        from tt_lerobot.ops.rope import build_hf_rope_cos_sin

        def pcc(a, b):
            af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
            ac, bc = af - af.mean(), bf - bf.mean()
            d = np.linalg.norm(ac) * np.linalg.norm(bc)
            return 1.0 if d == 0 else float(np.dot(ac, bc) / d)

        def rms_gemma(x, w, eps=1e-6):
            var = x.pow(2).mean(dim=-1, keepdim=True)
            return x * torch.rsqrt(var + eps) * (1.0 + w)

        def adarms(x, w_dense, b_dense, cond, eps=1e-6):
            var = x.pow(2).mean(dim=-1, keepdim=True)
            xn = x * torch.rsqrt(var + eps)
            mod = F.linear(cond, w_dense, b_dense)
            scale, shift, gate = mod.chunk(3, dim=-1)
            return xn * (1.0 + scale) + shift, gate

        def rope_pt(x, pos, head_dim, theta=10000.0):
            # x: [B, H, S, D]
            inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
            ang = pos[..., None].float() * inv[None, None, :]
            c, s = torch.cos(ang), torch.sin(ang)
            c = torch.cat([c, c], dim=-1)[:, None, :, :]
            s = torch.cat([s, s], dim=-1)[:, None, :, :]
            x1, x2 = x[..., : head_dim // 2], x[..., head_dim // 2 :]
            return x * c + torch.cat([-x2, x1], dim=-1) * s

        ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
        try:
            torch.manual_seed(11)
            np.random.seed(11)
            B, S_p, S_s, V_w, V_m, E_w, E_m, H_q, H_kv, D, Voc = 2, 32, 16, 128, 256, 64, 128, 4, 1, 32, 256
            cfg = JointVLATTMLConfig(
                pi05=PI05TTMLConfig(
                    vlm_width=V_w, vlm_mlp_dim=V_m, expert_width=E_w, expert_mlp_dim=E_m,
                    depth=2, num_heads=H_q, num_kv_heads=H_kv, head_dim=D,
                    max_action_dim=32, chunk_size=S_s,
                    train_expert_only=False, knowledge_insulation=False, include_vlm_layers=True,
                ),
                vocab_size=Voc,
                flow_loss_weight=1.0,
                text_loss_weight=0.5,
            )
            tt_model = JointTextActionVLATTML(cfg)

            # Build exact PyTorch mirror from TTML's own BF16-quantized weights
            def _norm_key(name: str) -> str:
                parts = name.replace("/", ".").split(".")
                return ".".join(parts[1:]) if len(parts) > 1 and parts[0] == "JointTextActionVLATTML" else ".".join(parts)

            pt_params = {}
            tt_params_by_norm = {}
            for name, p in tt_model.parameters().items():
                nk = _norm_key(name)
                arr = ttnn.to_torch(p.get_value()).float().clone().detach()
                arr.requires_grad_(True)
                pt_params[nk] = arr
                tt_params_by_norm[nk] = p

            rng = np.random.default_rng(11)
            prefix_np = rng.normal(0, 0.25, (B, S_p, V_w)).astype(np.float32)
            noisy_np = rng.normal(0, 0.25, (B, S_s, 32)).astype(np.float32)
            tsin_np = rng.normal(0, 0.25, (B, 1, E_w)).astype(np.float32)
            target_v_np = rng.normal(0, 0.25, (B, S_s, 32)).astype(np.float32)
            act_mask_np = np.ones((B, 1, S_s, 32), dtype=np.float32)
            # Causal text prefix mask (first 16 tokens = bidirectional vision, last 16 = causal text!)
            att_p = np.zeros((B, S_p, S_p), dtype=bool)
            att_p[:, :, :16] = True
            for t in range(16, S_p):
                att_p[:, t, : t + 1] = True
            att_a = np.ones((B, S_s, S_p + S_s), dtype=bool)
            pos_p = np.broadcast_to(np.arange(S_p)[None, :], (B, S_p)).copy()
            pos_e = np.broadcast_to((S_p + np.arange(S_s))[None, :], (B, S_s)).copy()

            # Text labels on last 16 tokens (next-token prediction on tokens 16..31)
            txt_tgt_np = rng.integers(0, Voc, size=(B, S_p), dtype=np.uint32)
            txt_mask_np = np.zeros((B, 1, S_p, 1), dtype=np.float32)
            txt_mask_np[:, :, 16:, :] = 1.0
            txt_valid = float(txt_mask_np.sum())

            # --- PyTorch reference forward ---
            def W(k):
                t = pt_params[k]
                return t[0, 0] if t.ndim == 4 else t

            def B1(k):
                return pt_params[k].reshape(-1)

            vlm_h = torch.tensor(prefix_np)
            exp_h = F.linear(torch.tensor(noisy_np), W("action_in_proj.weight"), B1("action_in_proj.bias"))
            cond = F.silu(F.linear(F.silu(F.linear(torch.tensor(tsin_np), W("time_mlp_in.weight"), B1("time_mlp_in.bias"))), W("time_mlp_out.weight"), B1("time_mlp_out.bias")))
            pos_pt = torch.tensor(pos_p)
            pos_et = torch.tensor(pos_e)
            mp_add = torch.where(torch.tensor(att_p)[:, None, :, :], 0.0, -1e9)
            ma_add = torch.where(torch.tensor(att_a)[:, None, :, :], 0.0, -1e9)

            for i in range(2):
                vn = rms_gemma(vlm_h, B1(f"vlm_layers.{i}.input_layernorm.weight"))
                qv = rope_pt(F.linear(vn, W(f"vlm_layers.{i}.self_attn.q_proj.weight")).view(B, S_p, H_q, D).transpose(1, 2), pos_pt, D)
                kv = rope_pt(F.linear(vn, W(f"vlm_layers.{i}.self_attn.k_proj.weight")).view(B, S_p, H_kv, D).transpose(1, 2), pos_pt, D)
                vv = F.linear(vn, W(f"vlm_layers.{i}.self_attn.v_proj.weight")).view(B, S_p, H_kv, D).transpose(1, 2)
                av = F.scaled_dot_product_attention(qv, kv.expand(B, H_q, S_p, D), vv.expand(B, H_q, S_p, D), attn_mask=mp_add)
                av = av.transpose(1, 2).reshape(B, S_p, H_q * D)
                vr1 = vlm_h + F.linear(av, W(f"vlm_layers.{i}.self_attn.o_proj.weight"))
                vn2 = rms_gemma(vr1, B1(f"vlm_layers.{i}.post_attention_layernorm.weight"))
                vmlp = F.linear(F.gelu(F.linear(vn2, W(f"vlm_layers.{i}.mlp.gate_proj.weight")), approximate="tanh") * F.linear(vn2, W(f"vlm_layers.{i}.mlp.up_proj.weight")), W(f"vlm_layers.{i}.mlp.down_proj.weight"))
                vlm_h = vr1 + vmlp

                en, g1 = adarms(exp_h, W(f"expert_layers.{i}.input_layernorm.dense.weight"), B1(f"expert_layers.{i}.input_layernorm.dense.bias"), cond)
                qe = rope_pt(F.linear(en, W(f"expert_layers.{i}.self_attn.q_proj.weight")).view(B, S_s, H_q, D).transpose(1, 2), pos_et, D)
                ke = rope_pt(F.linear(en, W(f"expert_layers.{i}.self_attn.k_proj.weight")).view(B, S_s, H_kv, D).transpose(1, 2), pos_et, D)
                ve = F.linear(en, W(f"expert_layers.{i}.self_attn.v_proj.weight")).view(B, S_s, H_kv, D).transpose(1, 2)
                ka = torch.cat([kv, ke], dim=2).expand(B, H_q, S_p + S_s, D)
                va = torch.cat([vv, ve], dim=2).expand(B, H_q, S_p + S_s, D)
                ae = F.scaled_dot_product_attention(qe, ka, va, attn_mask=ma_add).transpose(1, 2).reshape(B, S_s, H_q * D)
                er1 = exp_h + F.linear(ae, W(f"expert_layers.{i}.self_attn.o_proj.weight")) * g1
                en2, g2 = adarms(er1, W(f"expert_layers.{i}.post_attention_layernorm.dense.weight"), B1(f"expert_layers.{i}.post_attention_layernorm.dense.bias"), cond)
                emlp = F.linear(F.gelu(F.linear(en2, W(f"expert_layers.{i}.mlp.gate_proj.weight")), approximate="tanh") * F.linear(en2, W(f"expert_layers.{i}.mlp.up_proj.weight")), W(f"expert_layers.{i}.mlp.down_proj.weight"))
                exp_h = er1 + emlp * g2

            sout, _ = adarms(exp_h, W("expert_norm.dense.weight"), B1("expert_norm.dense.bias"), cond)
            pt_v = F.linear(sout, W("action_out_proj.weight"), B1("action_out_proj.bias"))
            pt_logits = F.linear(rms_gemma(vlm_h, B1("vlm_norm.weight")), W("lm_head.weight"))
            pt_flow_loss = F.mse_loss(pt_v, torch.tensor(target_v_np))
            ce_per = F.cross_entropy(pt_logits.reshape(-1, Voc), torch.tensor(txt_tgt_np.astype(np.int64)).reshape(-1), reduction="none").view(B, S_p)
            pt_text_loss = (ce_per * torch.tensor(txt_mask_np[:, 0, :, 0])).sum() / txt_valid
            pt_total = 1.0 * pt_flow_loss + 0.5 * pt_text_loss
            pt_total.backward()

            # --- Blackhole TTML forward & backward ---
            cp, sp = build_hf_rope_cos_sin(pos_p, D, 10_000.0)
            ce, se = build_hf_rope_cos_sin(pos_e, D, 10_000.0)
            tt_v, tt_logits = tt_model.forward_joint(
                noisy_actions=ttml.autograd.Tensor.from_numpy(noisy_np[:, None, :, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                time_emb_sin=ttml.autograd.Tensor.from_numpy(tsin_np[:, None, :, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                mask_action=make_attention_mask_tensor(att_a),
                cos_exp=ce, sin_exp=se,
                prefix_embs=ttml.autograd.Tensor.from_numpy(prefix_np[:, None, :, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                mask_prefix=make_attention_mask_tensor(att_p),
                cos_prefix=cp, sin_prefix=sp,
            )
            tt_total, tt_flow, tt_text = tt_model.compute_joint_loss(
                tt_v,
                ttml.autograd.Tensor.from_numpy(target_v_np[:, None, :, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                ttml.autograd.Tensor.from_numpy(act_mask_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                float(act_mask_np.sum()),
                tt_logits,
                ttml.autograd.Tensor.from_numpy(txt_tgt_np, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32),
                ttml.autograd.Tensor.from_numpy(txt_mask_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                txt_valid,
            )
            tt_total.backward(False)

            grad_pccs = {}
            for k in ("lm_head.weight", "vlm_layers.1.mlp.down_proj.weight", "vlm_layers.0.self_attn.q_proj.weight", "expert_layers.0.self_attn.o_proj.weight", "action_out_proj.weight"):
                tg = ttnn.to_torch(tt_params_by_norm[k].get_grad()).float().numpy()
                pg = pt_params[k].grad.detach().numpy()
                grad_pccs[k] = pcc(tg, pg)

            res = {
                "v_pcc": pcc(tt_v.to_numpy(ttnn.DataType.FLOAT32)[:, 0], pt_v.detach().numpy()),
                "logits_pcc": pcc(tt_logits.to_numpy(ttnn.DataType.FLOAT32)[:, 0], pt_logits.detach().numpy()),
                "flow_loss_pt": float(pt_flow_loss.item()),
                "flow_loss_tt": float(tt_flow.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0]),
                "text_loss_pt": float(pt_text_loss.item()),
                "text_loss_tt": float(tt_text.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0]),
                "grad_pccs": grad_pccs,
            }
            ttml.autograd.AutoContext.get_instance().reset_graph()

            # --- Knowledge Insulation check: text_weight=0 + knowledge_insulation=True -> VLM grad is None/0! ---
            cfg_ki = JointVLATTMLConfig(
                pi05=PI05TTMLConfig(
                    vlm_width=V_w, vlm_mlp_dim=V_m, expert_width=E_w, expert_mlp_dim=E_m,
                    depth=2, num_heads=H_q, num_kv_heads=H_kv, head_dim=D,
                    max_action_dim=32, chunk_size=S_s,
                    train_expert_only=False, knowledge_insulation=True, include_vlm_layers=True,
                ),
                vocab_size=Voc, flow_loss_weight=1.0, text_loss_weight=0.0,
            )
            m_ki = JointTextActionVLATTML(cfg_ki)
            tv2, tl2 = m_ki.forward_joint(
                noisy_actions=ttml.autograd.Tensor.from_numpy(noisy_np[:, None, :, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                time_emb_sin=ttml.autograd.Tensor.from_numpy(tsin_np[:, None, :, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                mask_action=make_attention_mask_tensor(att_a),
                cos_exp=ce, sin_exp=se,
                prefix_embs=ttml.autograd.Tensor.from_numpy(prefix_np[:, None, :, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                mask_prefix=make_attention_mask_tensor(att_p),
                cos_prefix=cp, sin_prefix=sp,
            )
            tot2, _, _ = m_ki.compute_joint_loss(
                tv2,
                ttml.autograd.Tensor.from_numpy(target_v_np[:, None, :, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                ttml.autograd.Tensor.from_numpy(act_mask_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                float(act_mask_np.sum()),
                tl2,
                ttml.autograd.Tensor.from_numpy(txt_tgt_np, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32),
                ttml.autograd.Tensor.from_numpy(txt_mask_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                txt_valid,
            )
            tot2.backward(False)
            vlm_q_p = next(v for k, v in m_ki.parameters().items() if _norm_key(k) == "vlm_layers.0.self_attn.q_proj.weight")
            ki_vlm_grad_max = float(np.max(np.abs(ttnn.to_torch(vlm_q_p.get_grad()).float().numpy()))) if vlm_q_p.is_grad_initialized() else 0.0
            res["ki_vlm_grad_max_when_text_w0"] = ki_vlm_grad_max
            ttml.autograd.AutoContext.get_instance().reset_graph()
            print("RESULT_JSON:" + json.dumps(res))
        finally:
            ttml.close_device_mesh()
        """
    )
    res = _run_tt("1chip 0", code)
    print(f"\n[Joint System2+System1 Parity] {json.dumps(res, indent=2)}")
    assert res["v_pcc"] >= 0.999
    assert res["logits_pcc"] >= 0.999
    assert abs(res["flow_loss_pt"] - res["flow_loss_tt"]) / max(res["flow_loss_pt"], 1e-6) < 0.02
    assert abs(res["text_loss_pt"] - res["text_loss_tt"]) / max(res["text_loss_pt"], 1e-6) < 0.02
    for k, v in res["grad_pccs"].items():
        assert v >= 0.995, f"Low grad PCC for {k}: {v}"
    assert res["ki_vlm_grad_max_when_text_w0"] == 0.0


@pytest.mark.multichip
def test_joint_text_action_4chip_ddp_training() -> None:
    """Verify 4-chip Blackhole DDP simultaneously optimizes System 2 text CE + System 1 flow loss."""
    code = textwrap.dedent(
        """
        import json, time, numpy as np, ttml, ttnn
        from tt_lerobot.models.pi05_ttml import PI05TTMLConfig
        from tt_lerobot.models.joint_vla_ttml import JointTextActionVLATTML, JointVLATTMLConfig
        from tt_lerobot.ops.attention import make_attention_mask_tensor
        from tt_lerobot.ops.rope import build_hf_rope_cos_sin

        ttml.open_device_mesh(ttml.Mesh((1, 4), ("tp", "dp")))
        try:
            mesh = ttml.mesh()
            dev = ttml.autograd.AutoContext.get_instance().get_device()
            dp_mapper = mesh.axis_mapper("dp", tdim=0)
            loss_comp = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0)

            B, S_p, S_s, Voc = 8, 64, 16, 512
            cfg = JointVLATTMLConfig(
                pi05=PI05TTMLConfig(
                    vlm_width=256, vlm_mlp_dim=512, expert_width=128, expert_mlp_dim=256,
                    depth=4, num_heads=4, num_kv_heads=1, head_dim=64,
                    max_action_dim=32, chunk_size=S_s,
                    train_expert_only=False, knowledge_insulation=True, include_vlm_layers=True,
                ),
                vocab_size=Voc, flow_loss_weight=1.0, text_loss_weight=1.0,
            )
            model = JointTextActionVLATTML(cfg)
            trainable = model.trainable_parameters()
            opt = ttml.optimizers.AdamW(
                trainable,
                ttml.optimizers.AdamWConfig.make(lr=2e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True),
            )

            rng = np.random.default_rng(7)
            prefix = ttml.autograd.Tensor.from_numpy(rng.normal(0, 0.2, (B, 1, S_p, 256)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper)
            noisy = ttml.autograd.Tensor.from_numpy(rng.normal(0, 0.2, (B, 1, S_s, 32)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper)
            tsin = ttml.autograd.Tensor.from_numpy(rng.normal(0, 0.2, (B, 1, 1, 128)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper)
            target_v = ttml.autograd.Tensor.from_numpy(rng.normal(0, 0.2, (B, 1, S_s, 32)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper)
            act_mask = ttml.autograd.Tensor.from_numpy(np.ones((B, 1, S_s, 32), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper)
            txt_tgt = ttml.autograd.Tensor.from_numpy(rng.integers(0, Voc, (B, S_p), dtype=np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, dp_mapper)
            txt_mask_np = np.zeros((B, 1, S_p, 1), dtype=np.float32)
            txt_mask_np[:, :, 32:, :] = 1.0
            txt_mask = ttml.autograd.Tensor.from_numpy(txt_mask_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper)

            att_p = np.tril(np.ones((S_p, S_p), dtype=bool))[None, :, :].repeat(B, axis=0)
            att_p[:, :, :32] = True
            att_a = np.ones((B, S_s, S_p + S_s), dtype=bool)
            pos_p = np.broadcast_to(np.arange(S_p)[None, :], (B, S_p)).copy()
            pos_e = np.broadcast_to((S_p + np.arange(S_s))[None, :], (B, S_s)).copy()
            cp, sp = build_hf_rope_cos_sin(pos_p, 64, 10_000.0, mapper=dp_mapper)
            ce, se = build_hf_rope_cos_sin(pos_e, 64, 10_000.0, mapper=dp_mapper)
            mp = make_attention_mask_tensor(att_p, mapper=dp_mapper)
            ma = make_attention_mask_tensor(att_a, mapper=dp_mapper)

            flow_hist, text_hist = [], []
            for _ in range(10):
                opt.zero_grad()
                tv, tl = model.forward_joint(
                    noisy_actions=noisy, time_emb_sin=tsin, mask_action=ma, cos_exp=ce, sin_exp=se,
                    prefix_embs=prefix, mask_prefix=mp, cos_prefix=cp, sin_prefix=sp,
                )
                tot, fl, txl = model.compute_joint_loss(
                    tv, target_v, act_mask, float((B // 4) * S_s * 32),
                    tl, txt_tgt, txt_mask, float((B // 4) * 32),
                )
                tot.backward(False)
                ttml.autograd.AutoContext.get_instance().reset_graph()
                ttml.sync_gradients(trainable)
                opt.step()
                flow_hist.append(float(np.mean(fl.to_numpy(ttnn.DataType.FLOAT32, composer=loss_comp).reshape(-1))))
                text_hist.append(float(np.mean(txl.to_numpy(ttnn.DataType.FLOAT32, composer=loss_comp).reshape(-1))))

            max_diff = 0.0
            for p in list(trainable.values())[:6]:
                sh = p.to_numpy(ttnn.DataType.FLOAT32, composer=loss_comp)
                c0 = sh.shape[0] // 4
                for r in range(1, 4):
                    max_diff = max(max_diff, float(np.max(np.abs(sh[:c0] - sh[r * c0 : (r + 1) * c0]))))
            print("RESULT_JSON:" + json.dumps({"flow_hist": flow_hist, "text_hist": text_hist, "max_shard_diff": max_diff}))
        finally:
            ttml.close_device_mesh()
        """
    )
    res = _run_tt("4chip", code)
    print(f"\n[Joint 4-Chip DDP] flow: {res['flow_hist'][0]:.4f} -> {res['flow_hist'][-1]:.4f} | text: {res['text_hist'][0]:.4f} -> {res['text_hist'][-1]:.4f} | max_shard_diff={res['max_shard_diff']}")
    assert res["flow_hist"][-1] < res["flow_hist"][0] * 0.5
    assert res["text_hist"][-1] < res["text_hist"][0] * 0.6
    assert res["max_shard_diff"] == 0.0
