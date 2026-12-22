"""On-device Blackhole ``ttml`` Real-Time Chunking ``mode='guided'`` (Inference-Time Pseudoinverse Guidance, TSR-2).

Implements exact 1:1 parity with unmodified ``lerobot.policies.rtc.modeling_rtc.RTCProcessor.denoise_step``
using Blackhole ``ttml`` autograd VJP through the KV-cached Action Expert (with model weights
frozen so only ``x_t`` receives gradients — zero weight-gradient DRAM overhead):

  x1_t       = x_t - t * v_t(x_t)
  err        = (prev_chunk_left_over - x1_t) * weights
  dv_dxt     = d/d(x_t) <v_t(x_t), err.detach()>            [on Blackhole ttml]
  correction = err - t * dv_dxt
  v_guided   = v_t - clamp(c * inv_r2, max_guidance_weight) * correction
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import torch
import ttml
import ttnn


def make_tt_rtc_guided_step(
    denoise_tt_fn: Callable[[ttml.autograd.Tensor, torch.Tensor], ttml.autograd.Tensor],
    *,
    rtc_processor,
    prev_chunk_left_over: Optional[torch.Tensor],
    inference_delay: Optional[int],
    execution_horizon: Optional[int],
    device: torch.device,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Wrap a Blackhole ``denoise_tt_fn(x_t_tt, timestep) -> v_t_tt`` with exact RTC ``mode='guided'`` VJP."""

    def _guided_step(input_x_t: torch.Tensor, current_timestep: torch.Tensor) -> torch.Tensor:
        if prev_chunk_left_over is None or rtc_processor is None:
            x_np = np.ascontiguousarray(input_x_t.detach().float().cpu().numpy()[:, None, :, :], dtype=np.float32)
            x_tt = ttml.autograd.Tensor.from_numpy(x_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
            x_tt.set_requires_grad(False)
            with ttml.common.utils.no_grad():
                v_tt = denoise_tt_fn(x_tt, current_timestep)
            v_np = v_tt.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :]
            return torch.from_numpy(np.array(v_np, dtype=np.float32, copy=True)).to(device=device, dtype=torch.float32)

        x_t = input_x_t.detach().float()
        squeezed = False
        if x_t.ndim < 3:
            x_t = x_t.unsqueeze(0)
            squeezed = True

        prev = prev_chunk_left_over.detach().float().to(device=x_t.device)
        if prev.ndim < 3:
            prev = prev.unsqueeze(0)

        exec_h = int(execution_horizon) if execution_horizon is not None else int(rtc_processor.rtc_config.execution_horizon)
        if exec_h > prev.shape[1]:
            exec_h = int(prev.shape[1])

        bsize, chunk_size, action_dim = x_t.shape
        if prev.shape[1] < chunk_size or prev.shape[2] < action_dim:
            padded = torch.zeros((bsize, chunk_size, action_dim), dtype=torch.float32, device=x_t.device)
            padded[:, : prev.shape[1], : prev.shape[2]] = prev
            prev = padded

        delay = int(inference_delay or 0)
        weights = (
            rtc_processor.get_prefix_weights(delay, exec_h, chunk_size)
            .to(device=x_t.device, dtype=torch.float32)
            .unsqueeze(0)
            .unsqueeze(-1)
        )

        # Scalar time t in [0, 1] (upstream convention: integrates from t=1 -> t=0; tau = 1 - t)
        t_val = float(current_timestep.float().reshape(-1)[0].item())
        tau = 1.0 - t_val

        # 1. Forward through KV-cached Action Expert on Blackhole with ONLY x_t requiring grad
        x_np = np.ascontiguousarray(x_t.cpu().numpy()[:, None, :, :], dtype=np.float32)
        x_tt = ttml.autograd.Tensor.from_numpy(x_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        x_tt.set_requires_grad(True)

        v_tt = denoise_tt_fn(x_tt, current_timestep)
        v_t = torch.from_numpy(np.array(v_tt.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :], dtype=np.float32, copy=True)).to(
            device=x_t.device
        )

        # 2. Exact x1_t and prefix error matching RTCProcessor.denoise_step
        x1_t = x_t - t_val * v_t
        err = (prev - x1_t) * weights

        # 3. Exact VJP on Blackhole ttml: dv_dxt = d/d(x_t) <v_t(x_t), err.detach()>
        err_np = np.ascontiguousarray(err.cpu().numpy()[:, None, :, :], dtype=np.float32)
        err_tt = ttml.autograd.Tensor.from_numpy(err_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        err_tt.set_requires_grad(False)
        numel = float(bsize * chunk_size * action_dim)
        dot_mean = ttml.ops.unary.mean(ttml.ops.binary.mul(v_tt, err_tt))
        dot_mean.backward(False)
        dv_dxt = (ttnn.to_torch(x_tt.get_grad()).float()[:, 0, :, :] * numel).to(device=x_t.device)
        ttml.autograd.AutoContext.get_instance().reset_graph()

        # 4. Exact pseudoinverse guidance weight & correction (matches RTCProcessor.denoise_step 1:1)
        correction = err - t_val * dv_dxt

        max_gw = torch.as_tensor(float(rtc_processor.rtc_config.max_guidance_weight), dtype=torch.float32)
        tau_t = torch.as_tensor(tau, dtype=torch.float32)
        sq_1_m_tau = (1.0 - tau_t) ** 2
        inv_r2 = (sq_1_m_tau + tau_t**2) / sq_1_m_tau
        c = torch.nan_to_num((1.0 - tau_t) / tau_t, posinf=float(max_gw.item()))
        guidance_weight = torch.nan_to_num(c * inv_r2, posinf=float(max_gw.item()))
        guidance_weight = torch.minimum(guidance_weight, max_gw)

        result = v_t - guidance_weight.to(device=x_t.device) * correction

        if squeezed:
            result = result.squeeze(0)
            correction = correction.squeeze(0)
            x1_t = x1_t.squeeze(0)
            err = err.squeeze(0)

        rtc_processor.track(
            time=current_timestep,
            x1_t=x1_t,
            correction=correction,
            err=err,
            weights=weights,
            guidance_weight=guidance_weight,
            inference_delay=delay,
            execution_horizon=exec_h,
        )
        return result.to(device=device, dtype=torch.float32)

    return _guided_step
