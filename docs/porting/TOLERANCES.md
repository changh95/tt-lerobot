# Numerical Tolerances (BF16 `tt-train` / `ttml` on Blackhole)

Reference oracle: unmodified PyTorch (`torch==2.11.0+cpu`) executing in `float32` (and `bfloat16` comparator) on the exact same inputs and weights.

## Parity Criteria
| Category | Metric | Target Gate | Notes |
| :--- | :--- | :--- | :--- |
| Elementary / Norm / MLP forward | PCC vs PyTorch fp32 | `>= 0.999` | BF16 mantissa is 7 bits (~`7.8e-3` ULP); RMSNorm/SwiGLU/GeGLU/AdaRMS all BF16 device ops |
| Elementary / Norm / MLP backward | Gradient PCC vs PyTorch fp32 | `>= 0.99` | Per-parameter & input gradient check |
| Elementary / Norm / MLP backward | Gradient rel-L2 vs PyTorch fp32 | `<= 0.03` | Tightened to `<= 0.05` for multi-stage composite blocks (SDPA + RoPE + AdaRMS) |
| SDPA forward (SmolVLA `head_dim=64`, `π0.5` `head_dim=256`, GQA, arbitrary mask, `S_q != S_k`) | Output PCC vs PyTorch fp32 | `>= 0.999` | Uses `scaled_dot_product_attention_composite` |
| SDPA backward (`dQ`, `dK`, `dV`) | Gradient PCC vs PyTorch fp32 | `>= 0.99` | Includes frozen-K/V grad skip (`train_expert_only`, `knowledge_insulation`) |
| Full Transformer Expert Layer (SmolVLA self/cross, `π0.5` joint + `adaRMS`) | Output PCC / Grad PCC | `>= 0.998` / `>= 0.985` | End-to-end single-layer parity before multi-layer model assembly |
| 10-step `AdamW` trajectory | Monotonic loss drop matching PyTorch BF16 | Final loss within 5% of PyTorch BF16 | Function-space convergence check (per `tt_rsl_rl` ADR-0001) |
