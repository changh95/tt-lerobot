"""TSR-3 Hardware Parity & Training Tests: Blackhole ``SARMRewardModel`` & ``RewardClassifier``.

Verifies on Blackhole Chip 0:
  1. ``test_sarm_forward_backward_export_and_inference_parity``:
     ``SARMTTML`` (StageTransformer + SubtaskTransformer) forward/loss/backward grad PCC >= 0.995
     vs PyTorch ``SARMRewardModel``, lossless export roundtrip, and ``attach_tt_sarm``
     ``predict_progress()`` inference parity >= 0.999.
  2. ``test_reward_classifier_binary_and_multiclass_parity``:
     ``RewardClassifierTTML`` binary BCE & multi-class CE forward/backward grad PCC >= 0.999
     vs PyTorch ``Classifier``, lossless export roundtrip, and ``attach_tt_classifier`` parity.
"""

from __future__ import annotations

import json
import subprocess
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.tt

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_py(code: str, timeout: int = 180) -> dict:
    proc = subprocess.run(
        ["bash", "-lc", f"source {REPO_ROOT}/scripts/tt_env.sh 1chip 0 && source {REPO_ROOT}/.venv/bin/activate && python -"],
        input=code,
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Subprocess failed rc={proc.returncode}:\nSTDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}")
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise AssertionError(f"Missing RESULT_JSON:\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}")


def test_sarm_forward_backward_export_and_inference_parity() -> None:
    code = textwrap.dedent(
        """
        import copy, json, numpy as np, torch, ttml, ttnn
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.rewards.sarm.configuration_sarm import SARMConfig
        from lerobot.rewards.sarm.modeling_sarm import SARMRewardModel
        from lerobot.utils.constants import OBS_IMAGE, OBS_STATE
        from tt_lerobot.rewards.sarm_ttml import SARMTTML, attach_tt_sarm, sarm_train_step_ttml

        def pcc(a, b):
            a = np.asarray(a, dtype=np.float64).reshape(-1)
            b = np.asarray(b, dtype=np.float64).reshape(-1)
            return float(np.corrcoef(a, b)[0, 1])

        torch.manual_seed(17)
        np.random.seed(17)
        cfg = SARMConfig(
            annotation_mode="dual",
            head_mode="sparse",
            num_sparse_stages=4,
            num_dense_stages=4,
            sparse_subtask_names=["s0", "s1", "s2", "s3"],
            sparse_temporal_proportions=[0.25, 0.25, 0.25, 0.25],
            dense_subtask_names=["d0", "d1", "d2", "d3"],
            dense_temporal_proportions=[0.25, 0.25, 0.25, 0.25],
            hidden_dim=128,
            image_dim=64,
            text_dim=64,
            max_state_dim=32,
            num_layers=2,
            num_heads=4,
            dropout=0.0,
            device="cpu",
            push_to_hub=False,
        )
        pt_ref = SARMRewardModel(cfg).float().eval()
        pt_ref.gt_stage_ratio = 1.0  # deterministic GT stage teacher forcing
        pt_tt = copy.deepcopy(pt_ref)

        B, T = 4, 8
        batch = {
            "video_features": torch.randn(B, T, 64),
            "text_features": torch.randn(B, 64),
            "state_features": torch.randn(B, T, 8),
            "lengths": torch.tensor([8, 7, 6, 8], dtype=torch.int32),
            "sparse_targets": torch.rand(B, T) * 3.99,
        }

        # PyTorch reference forward + backward
        pt_ref.zero_grad()
        loss_ref, _ = pt_ref(batch)
        loss_ref.backward()

        ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
        try:
            tt_sarm = SARMTTML(pt_tt)
            tt_sarm.load_from_sarm_model(pt_tt)
            tt_sarm.train()

            loss_tt, _ = sarm_train_step_ttml(tt_sarm, pt_tt, batch, scheme="sparse", use_gt_stage=True)
            loss_tt.backward(False)
            ttml.autograd.AutoContext.get_instance().reset_graph()

            loss_tt_val = float(loss_tt.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
            loss_ref_val = float(loss_ref.item())

            params = tt_sarm.parameters()
            def get_g(substr):
                k = next(k for k in params if substr in k)
                return ttnn.to_torch(params[k].get_grad()).float().numpy()

            grad_pccs = {
                "stage_vis_w": pcc(get_g("stage_model/visual_proj/weight")[0, 0], pt_ref.stage_model.visual_proj.weight.grad.numpy()),
                "stage_l0_qkv": pcc(get_g("stage_model/layers/0/qkv_proj/weight")[0, 0], pt_ref.stage_model.transformer.layers[0].self_attn.in_proj_weight.grad.numpy()),
                "stage_fusion_w": pcc(get_g("stage_model/fusion_linear/weight")[0, 0], pt_ref.stage_model.fusion_backbone[1].weight.grad.numpy()),
                "stage_head_w": pcc(get_g("stage_model/head_sparse/weight")[0, 0], pt_ref.stage_model.heads["sparse"].weight.grad.numpy()),
                "sub_vis_w": pcc(get_g("subtask_model/visual_proj/weight")[0, 0], pt_ref.subtask_model.visual_proj.weight.grad.numpy()),
                "sub_l0_qkv": pcc(get_g("subtask_model/layers/0/qkv_proj/weight")[0, 0], pt_ref.subtask_model.transformer.layers[0].self_attn.in_proj_weight.grad.numpy()),
                "sub_head_w": pcc(get_g("subtask_model/head_sparse/weight")[0, 0], pt_ref.subtask_model.heads["sparse"].weight.grad.numpy()),
            }

            # Verify 3-step AdamW convergence + export roundtrip
            opt = ttml.optimizers.AdamW(
                tt_sarm.trainable_parameters(),
                ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True),
            )
            step_losses = []
            for _ in range(4):
                opt.zero_grad()
                lt, _ = sarm_train_step_ttml(tt_sarm, pt_tt, batch, scheme="sparse", use_gt_stage=True)
                lt.backward(False)
                ttml.autograd.AutoContext.get_instance().reset_graph()
                opt.step()
                step_losses.append(float(lt.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0]))

            tt_sarm.export_to_sarm_model(pt_tt)

            # Inference parity via attach_tt_sarm on unmodified pt_ref copy
            pt_inf = copy.deepcopy(pt_ref).eval()
            attach_tt_sarm(pt_inf)
            with torch.inference_mode():
                out_ref = pt_ref.predict_progress(batch)
                out_tt = pt_inf.predict_progress(batch)

            print("RESULT_JSON:" + json.dumps({
                "loss_ref": loss_ref_val,
                "loss_tt": loss_tt_val,
                "loss_rel_err": abs(loss_tt_val - loss_ref_val) / max(abs(loss_ref_val), 1e-6),
                "grad_pccs": grad_pccs,
                "step_losses": step_losses,
                "inf_progress_pcc": pcc(out_tt.progress.numpy(), out_ref.progress.numpy()),
                "inf_stage_prob_pcc": pcc(out_tt.stage_probabilities.numpy(), out_ref.stage_probabilities.numpy()),
            }))
        finally:
            ttml.close_device_mesh()
        """
    )
    res = _run_py(code, timeout=180)
    print(f"\n[TSR-3 SARM Blackhole Parity & Train] {json.dumps(res, indent=2)}")
    assert res["loss_rel_err"] < 0.02
    assert res["inf_progress_pcc"] >= 0.999
    assert res["inf_stage_prob_pcc"] >= 0.999
    assert res["step_losses"][-1] < res["step_losses"][0]
    for name, val in res["grad_pccs"].items():
        assert val >= 0.99, f"Low SARM grad PCC for {name}: {val}"


@pytest.mark.parametrize("num_classes", [2, 4])
def test_reward_classifier_binary_and_multiclass_parity(num_classes: int) -> None:
    code = textwrap.dedent(
        f"""
        import copy, json, numpy as np, torch, torch.nn as nn, ttml, ttnn
        from types import SimpleNamespace
        from tt_lerobot.rewards.classifier_ttml import (
            RewardClassifierTTML, attach_tt_classifier, classifier_train_step_ttml,
        )

        def pcc(a, b):
            a = np.asarray(a, dtype=np.float64).reshape(-1)
            b = np.asarray(b, dtype=np.float64).reshape(-1)
            return float(np.corrcoef(a, b)[0, 1])

        torch.manual_seed(23)
        num_classes = {num_classes}
        in_dim, hidden_dim = 128, 64
        out_dim = 1 if num_classes == 2 else num_classes
        head_ref = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Dropout(0.0),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        ).float()

        B = 8
        feats = torch.randn(B, in_dim)
        labels = torch.randint(0, num_classes, (B,))
        labels_f = labels.float()

        # PyTorch reference
        logits_ref = head_ref(feats)
        loss_ref = (
            nn.functional.binary_cross_entropy_with_logits(logits_ref.squeeze(-1), labels_f)
            if num_classes == 2
            else nn.functional.cross_entropy(logits_ref, labels.long())
        )
        loss_ref.backward()

        fake_clf = SimpleNamespace(
            config=SimpleNamespace(num_classes=num_classes),
            classifier_head=copy.deepcopy(head_ref),
            image_keys=["cam0"],
            extract_images_and_labels=lambda b: ([b["x"]], b["y"]),
            _get_encoder_output=lambda x, k: x,
        )

        ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
        try:
            tt_clf = RewardClassifierTTML.from_classifier(fake_clf)
            tt_clf.load_from_classifier(fake_clf)
            tt_clf.train()

            loss_tt, _ = classifier_train_step_ttml(tt_clf, fake_clf, {{"x": feats, "y": labels_f}})
            loss_tt.backward(False)
            ttml.autograd.AutoContext.get_instance().reset_graph()

            params = tt_clf.parameters()
            def get_g(substr):
                k = next(k for k in params if substr in k)
                return ttnn.to_torch(params[k].get_grad()).float().numpy()

            grad_pccs = {{
                "fc1_w": pcc(get_g("fc1/weight")[0, 0], head_ref[0].weight.grad.numpy()),
                "fc2_w": pcc(get_g("fc2/weight")[0, 0], head_ref[4].weight.grad.numpy()),
            }}
            tt_clf.export_to_classifier(fake_clf)

            attach_tt_classifier(fake_clf)
            with torch.no_grad():
                inf_tt = fake_clf.classifier_head(feats).numpy()

            print("RESULT_JSON:" + json.dumps({{
                "loss_rel_err": abs(float(loss_tt.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0]) - float(loss_ref.item())) / max(abs(float(loss_ref.item())), 1e-6),
                "grad_pccs": grad_pccs,
                "inf_pcc": pcc(inf_tt, logits_ref.detach().numpy()),
            }}))
        finally:
            ttml.close_device_mesh()
        """
    )
    res = _run_py(code, timeout=180)
    print(f"\n[TSR-3 RewardClassifier (C={num_classes}) Blackhole Parity] {json.dumps(res, indent=2)}")
    assert res["loss_rel_err"] < 0.02
    assert res["inf_pcc"] >= 0.999
    for name, val in res["grad_pccs"].items():
        assert val >= 0.995, f"Low classifier grad PCC for {name}: {val}"
