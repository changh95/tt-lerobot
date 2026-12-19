"""Gate 0 hardware smoke tests for QuietBox 2 (1-chip & 4-chip P300_X2 DDP).

Run:
  # 1-chip smoke:
  source scripts/tt_env.sh 1chip 0
  python tests/test_phase0_smoke.py --mode 1chip

  # 4-chip DDP smoke:
  source scripts/tt_env.sh 4chip
  python tests/test_phase0_smoke.py --mode 4chip
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import ttml
import ttnn
from ttml.modules import AbstractModuleBase, LinearLayer


class TinyMLP(AbstractModuleBase):
    """Two-layer SiLU MLP with RMSNorm in TTML."""

    def __init__(self, in_dim: int = 64, hidden_dim: int = 128, out_dim: int = 32):
        super().__init__()
        self.fc1 = LinearLayer(in_dim, hidden_dim, has_bias=True)
        self.gamma = ttml.modules.Parameter(
            ttml.autograd.Tensor.from_numpy(
                np.ones((1, 1, 1, hidden_dim), dtype=np.float32),
                ttnn.Layout.TILE,
                ttnn.DataType.BFLOAT16,
            )
        )
        self.fc2 = LinearLayer(hidden_dim, out_dim, has_bias=True)

    def forward(self, x):
        h = self.fc1(x)
        h = ttml.ops.rmsnorm.rmsnorm(h, self.gamma.tensor, 1e-6)
        h = ttml.ops.unary.silu(h)
        return self.fc2(h)


def check_lerobot_coexistence() -> None:
    import lerobot
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    smol_cfg = SmolVLAConfig()
    pi05_cfg = PI05Config()
    print(
        f"[gate0] lerobot={lerobot.__version__} numpy={np.__version__} torch={torch.__version__} "
        f"SmolVLA(chunk={smol_cfg.chunk_size}) PI05(chunk={pi05_cfg.chunk_size})"
    )


def run_1chip_smoke(steps: int = 30) -> None:
    check_lerobot_coexistence()
    ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
    try:
        # 1. NumPy 2.x round-trip verification
        rng = np.random.default_rng(42)
        arr = rng.standard_normal((4, 1, 32, 64)).astype(np.float32)
        t = ttml.autograd.Tensor.from_numpy(arr, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        back = t.to_numpy(ttnn.DataType.FLOAT32)
        max_err = float(np.max(np.abs(arr - back)))
        assert max_err < 0.05, f"BF16 round-trip error too large: {max_err}"
        print(f"[1chip] NumPy 2.x <-> ttml round-trip OK (max_abs_err={max_err:.5f})")

        # 2. Synthetic regression with TinyMLP + AdamW
        w_true = rng.standard_normal((64, 32)).astype(np.float32) * 0.5
        x_np = rng.standard_normal((32, 1, 32, 64)).astype(np.float32)
        y_np = (np.tanh(x_np @ w_true) + 0.1 * (x_np @ w_true)).astype(np.float32)

        model = TinyMLP(64, 128, 32)
        model.train()
        opt_cfg = ttml.optimizers.AdamWConfig.make(
            lr=1e-2, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0
        )
        opt = ttml.optimizers.AdamW(model.parameters(), opt_cfg)

        tt_x = ttml.autograd.Tensor.from_numpy(x_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        tt_y = ttml.autograd.Tensor.from_numpy(y_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)

        losses: list[float] = []
        t0 = time.perf_counter()
        for step in range(steps):
            opt.zero_grad()
            pred = model(tt_x)
            loss = ttml.ops.loss.mse_loss(pred, tt_y, ttml.ops.ReduceType.MEAN)
            loss.backward(False)
            opt.step()
            ttml.autograd.AutoContext.get_instance().reset_graph()
            loss_val = float(loss.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
            losses.append(loss_val)
            if step in (0, 9, 19, steps - 1):
                print(f"[1chip] step={step:02d} loss={loss_val:.6f}")
        elapsed = time.perf_counter() - t0
        print(f"[1chip] {steps} steps in {elapsed:.2f}s | loss: {losses[0]:.6f} -> {losses[-1]:.6f}")
        assert np.isfinite(losses[-1]), "Final loss is not finite"
        assert losses[-1] < losses[0] * 0.2, f"Loss did not converge enough: {losses[0]} -> {losses[-1]}"
        print("[1chip] GATE 0b (1-chip) PASS")
    finally:
        ttml.close_device_mesh()


def run_4chip_ddp_smoke(steps: int = 20) -> None:
    check_lerobot_coexistence()
    ttml.open_device_mesh(ttml.Mesh((1, 4), ("tp", "dp")))
    try:
        mesh = ttml.mesh()
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        dp_mapper = mesh.axis_mapper("dp", tdim=0)
        loss_composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0)

        rng = np.random.default_rng(123)
        w_true = rng.standard_normal((64, 32)).astype(np.float32) * 0.5
        # Global batch = 128 -> 32 per chip across 4 chips
        x_np = rng.standard_normal((128, 1, 32, 64)).astype(np.float32)
        y_np = (np.tanh(x_np @ w_true) + 0.1 * (x_np @ w_true)).astype(np.float32)

        model = TinyMLP(64, 128, 32)
        model.train()
        opt_cfg = ttml.optimizers.AdamWConfig.make(
            lr=1e-2, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0
        )
        opt = ttml.optimizers.AdamW(model.parameters(), opt_cfg)

        tt_x = ttml.autograd.Tensor.from_numpy(x_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper)
        tt_y = ttml.autograd.Tensor.from_numpy(y_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper)

        losses: list[float] = []
        t0 = time.perf_counter()
        for step in range(steps):
            opt.zero_grad()
            pred = model(tt_x)
            loss = ttml.ops.loss.mse_loss(pred, tt_y, ttml.ops.ReduceType.MEAN)
            loss.backward(False)
            ttml.sync_gradients(model.parameters())
            opt.step()
            ttml.autograd.AutoContext.get_instance().reset_graph()
            loss_shards = loss.to_numpy(ttnn.DataType.FLOAT32, composer=loss_composer).reshape(-1)
            loss_val = float(np.mean(loss_shards))
            losses.append(loss_val)
            if step in (0, 9, steps - 1):
                print(
                    f"[4chip-ddp] step={step:02d} mean_loss={loss_val:.6f} "
                    f"shards={[round(float(v), 4) for v in loss_shards]}"
                )
        elapsed = time.perf_counter() - t0
        print(f"[4chip-ddp] {steps} steps in {elapsed:.2f}s | loss: {losses[0]:.6f} -> {losses[-1]:.6f}")

        # Verify parameter replication parity across all 4 chips
        param_composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0)
        for name, p in model.parameters().items():
            shards = p.to_numpy(ttnn.DataType.FLOAT32, composer=param_composer)
            chunk = shards.shape[0] // 4
            ref = shards[:chunk]
            max_diff = max(float(np.max(np.abs(ref - shards[i * chunk : (i + 1) * chunk]))) for i in range(1, 4))
            assert max_diff == 0.0, f"Parameter {name} diverged across chips: max_diff={max_diff}"
        print("[4chip-ddp] All 4 chips bit-identical parameters after synced AdamW steps")
        assert np.isfinite(losses[-1]), "Final loss is not finite"
        assert losses[-1] < losses[0] * 0.25, f"Loss did not converge enough: {losses[0]} -> {losses[-1]}"
        print("[4chip-ddp] GATE 0b (4-chip DDP) PASS")
    finally:
        ttml.close_device_mesh()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["1chip", "4chip"], required=True)
    parser.add_argument("--steps", type=int, default=None)
    args = parser.parse_args()
    if args.mode == "1chip":
        run_1chip_smoke(steps=args.steps or 30)
    else:
        run_4chip_ddp_smoke(steps=args.steps or 20)


if __name__ == "__main__":
    main()
