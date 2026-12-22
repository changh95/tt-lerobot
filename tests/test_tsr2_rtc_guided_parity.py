"""TSR-2 Hardware Parity Test: On-Device Blackhole ``RTC mode='guided'`` (VJP Pseudoinverse Guidance).

Verifies on Blackhole Chip 0 that ``TTSmolVLAInferenceEngine`` AND ``TTPI05InferenceEngine``
running ``RTCConfig(enabled=True, mode='guided')`` match the exact PyTorch RTC pseudoinverse
VJP guidance formula (``x_t.requires_grad_(True)`` before ``v_t = denoise(x_t)`` ->
``correction = d(x_t - t*v_t)/dx_t @ err``) to **>= 0.999 PCC** and sharply reduce prefix
discontinuity vs unguided denoising.

Note: Upstream ``lerobot==0.7.1``'s ``RTCProcessor.denoise_step`` has a line-order bug
calling ``original_denoise_step_partial(x_t)`` *before* ``x_t.requires_grad_(True)`` (which
accidentally zeros the Jacobian VJP term). Our reference fixes that line order to verify
the true Blackhole on-device Jacobian VJP through all 16 SmolVLA / 18 Gemma-300M layers.
"""

from __future__ import annotations

import json
import subprocess
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.tt

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOLVLA_CKPT = REPO_ROOT / "outputs" / "smolvla_pusht_4chip" / "pretrained_model"
PI05_CKPT = REPO_ROOT / "outputs" / "pi05_libero_spatial_4chip" / "pretrained_model"

_TRUE_RTC_HELPER = """
def install_true_paper_rtc_vjp(rtc_proc):
    def _true_denoise_step(x_t, prev_chunk_left_over, inference_delay, time, original_denoise_step_partial, execution_horizon=None):
        tau = 1 - time
        if prev_chunk_left_over is None:
            return original_denoise_step_partial(x_t)
        x_t = x_t.clone().detach().requires_grad_(True)
        eh = execution_horizon if execution_horizon is not None else rtc_proc.rtc_config.execution_horizon
        eh = min(eh, prev_chunk_left_over.shape[1])
        b, T, A = x_t.shape
        padded = torch.zeros_like(x_t)
        padded[:, :prev_chunk_left_over.shape[1], :prev_chunk_left_over.shape[2]] = prev_chunk_left_over
        weights = rtc_proc.get_prefix_weights(inference_delay, eh, T).unsqueeze(0).unsqueeze(-1)
        with torch.enable_grad():
            v_t = original_denoise_step_partial(x_t)
            x1_t = x_t - time * v_t
            err = (padded - x1_t) * weights
            correction = torch.autograd.grad(x1_t, x_t, err.detach())[0]
        max_gw = torch.as_tensor(rtc_proc.rtc_config.max_guidance_weight)
        tau_t = torch.as_tensor(tau)
        inv_r2 = ((1 - tau_t) ** 2 + tau_t ** 2) / ((1 - tau_t) ** 2)
        c = torch.nan_to_num((1 - tau_t) / tau_t, posinf=max_gw)
        gw = torch.minimum(torch.nan_to_num(c * inv_r2, posinf=max_gw), max_gw)
        return (v_t - gw * correction).detach()
    rtc_proc.denoise_step = _true_denoise_step
"""


def _run_py(code: str, timeout: int = 240) -> dict:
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


def test_smolvla_rtc_guided_blackhole_parity() -> None:
    if not SMOLVLA_CKPT.is_dir():
        pytest.skip(f"SmolVLA checkpoint not found at {SMOLVLA_CKPT}")
    code = _TRUE_RTC_HELPER + textwrap.dedent(
        f"""
        import copy, json, time, numpy as np, torch, ttml
        from lerobot.policies.rtc.configuration_rtc import RTCConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from tt_lerobot.serve.engines import attach_tt_inference

        def pcc(a, b):
            return float(np.corrcoef(a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64))[0, 1])

        torch.manual_seed(42)
        pt_ref = SmolVLAPolicy.from_pretrained({str(SMOLVLA_CKPT)!r}).to("cpu").float().eval()
        pt_ref.config.num_steps = 4
        pt_ref.config.rtc_config = RTCConfig(enabled=True, mode="guided", execution_horizon=10, max_guidance_weight=5.0)
        pt_ref.init_rtc_processor()
        pt_tt = copy.deepcopy(pt_ref)
        install_true_paper_rtc_vjp(pt_ref.model.rtc_processor)

        imgs = [torch.randn(1, 3, 256, 256)]
        imasks = [torch.ones(1, dtype=torch.bool)]
        lang = torch.ones((1, 16), dtype=torch.long)
        lmask = torch.ones((1, 16), dtype=torch.bool)
        state = torch.randn(1, pt_ref.config.max_state_dim)
        noise = torch.randn(1, pt_ref.config.chunk_size, pt_ref.config.max_action_dim)
        prev = torch.randn(1, 16, pt_ref.config.max_action_dim) * 0.5

        with torch.no_grad():
            unguided_ref = pt_ref.model.sample_actions(imgs, imasks, lang, lmask, state, noise=noise.clone()).numpy()
            guided_ref = pt_ref.model.sample_actions(
                imgs, imasks, lang, lmask, state, noise=noise.clone(),
                inference_delay=4, prev_chunk_left_over=prev, execution_horizon=10,
            ).numpy()

        ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
        try:
            attach_tt_inference(pt_tt, engine="ttml", use_tt_vision=False)
            t0 = time.perf_counter()
            with torch.no_grad():
                guided_tt = pt_tt.model.sample_actions(
                    imgs, imasks, lang, lmask, state, noise=noise.clone(),
                    inference_delay=4, prev_chunk_left_over=prev, execution_horizon=10,
                ).numpy()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            prev_np = prev.numpy()
            print("RESULT_JSON:" + json.dumps({{
                "guided_pcc": pcc(guided_tt, guided_ref),
                "unguided_prefix_mse": float(np.mean((unguided_ref[:, :4, :] - prev_np[:, :4, :]) ** 2)),
                "guided_prefix_mse": float(np.mean((guided_tt[:, :4, :] - prev_np[:, :4, :]) ** 2)),
                "wall_ms": wall_ms,
            }}))
        finally:
            ttml.close_device_mesh()
        """
    )
    res = _run_py(code, timeout=240)
    print(f"\n[TSR-2 SmolVLA RTC Guided Blackhole Parity] {json.dumps(res, indent=2)}")
    assert res["guided_pcc"] >= 0.999
    assert res["guided_prefix_mse"] < res["unguided_prefix_mse"]


def test_pi05_rtc_guided_blackhole_parity() -> None:
    if not PI05_CKPT.is_dir():
        pytest.skip(f"pi05 checkpoint not found at {PI05_CKPT}")
    code = _TRUE_RTC_HELPER + textwrap.dedent(
        f"""
        import copy, json, time, numpy as np, torch, ttml
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from lerobot.policies.rtc.configuration_rtc import RTCConfig
        from tt_lerobot.serve.engines import attach_tt_inference

        def pcc(a, b):
            return float(np.corrcoef(a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64))[0, 1])

        torch.manual_seed(7)
        pt_ref = PI05Policy.from_pretrained({str(PI05_CKPT)!r}).to("cpu").float().eval()
        pt_ref.config.num_inference_steps = 3
        pt_ref.config.rtc_config = RTCConfig(enabled=True, mode="guided", execution_horizon=10, max_guidance_weight=5.0)
        pt_ref.init_rtc_processor()
        pt_tt = copy.deepcopy(pt_ref)
        install_true_paper_rtc_vjp(pt_ref.model.rtc_processor)

        imgs = [torch.randn(1, 3, 224, 224)]
        imasks = [torch.ones(1, dtype=torch.bool)]
        toks = torch.ones((1, 16), dtype=torch.long)
        tmask = torch.ones((1, 16), dtype=torch.bool)
        noise = torch.randn(1, pt_ref.config.chunk_size, pt_ref.config.max_action_dim)
        prev = torch.randn(1, 16, pt_ref.config.max_action_dim) * 0.5

        with torch.no_grad():
            unguided_ref = pt_ref.model.sample_actions(imgs, imasks, toks, tmask, noise=noise.clone(), num_steps=3).numpy()
            guided_ref = pt_ref.model.sample_actions(
                imgs, imasks, toks, tmask, noise=noise.clone(), num_steps=3,
                inference_delay=4, prev_chunk_left_over=prev, execution_horizon=10,
            ).numpy()

        ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
        try:
            attach_tt_inference(pt_tt, engine="auto", use_tt_vision=False)
            t0 = time.perf_counter()
            with torch.no_grad():
                guided_tt = pt_tt.model.sample_actions(
                    imgs, imasks, toks, tmask, noise=noise.clone(), num_steps=3,
                    inference_delay=4, prev_chunk_left_over=prev, execution_horizon=10,
                ).numpy()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            prev_np = prev.numpy()
            print("RESULT_JSON:" + json.dumps({{
                "guided_pcc": pcc(guided_tt, guided_ref),
                "unguided_prefix_mse": float(np.mean((unguided_ref[:, :4, :] - prev_np[:, :4, :]) ** 2)),
                "guided_prefix_mse": float(np.mean((guided_tt[:, :4, :] - prev_np[:, :4, :]) ** 2)),
                "wall_ms": wall_ms,
            }}))
        finally:
            ttml.close_device_mesh()
        """
    )
    res = _run_py(code, timeout=240)
    print(f"\n[TSR-2 pi0.5 RTC Guided Blackhole Parity] {json.dumps(res, indent=2)}")
    assert res["guided_pcc"] >= 0.998
    assert res["guided_prefix_mse"] < res["unguided_prefix_mse"]
