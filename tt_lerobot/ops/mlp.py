"""Feed-forward MLP blocks for SmolVLA (SwiGLU) and π0.5 / Gemma (GeGLU)."""

from __future__ import annotations

import ttml
import ttnn
from ttml.modules import AbstractModuleBase, LinearLayer


class SwiGLUMLP(AbstractModuleBase):
    """Llama / SmolVLA SwiGLU MLP: ``down_proj(silu(gate_proj(x)) * up_proj(x))``.

    Keeps separate ``gate_proj``, ``up_proj``, ``down_proj`` matching HuggingFace
    parameter names for 1:1 safetensors and LoRA compatibility.
    """

    def __init__(self, hidden_size: int, intermediate_size: int, has_bias: bool = False) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = LinearLayer(hidden_size, intermediate_size, has_bias=has_bias)
        self.up_proj = LinearLayer(hidden_size, intermediate_size, has_bias=has_bias)
        self.down_proj = LinearLayer(intermediate_size, hidden_size, has_bias=has_bias)

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        gate = ttml.ops.unary.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(ttml.ops.binary.mul(gate, up))


class GeGLUMLP(AbstractModuleBase):
    """Gemma / π0.5 GeGLU MLP: ``down_proj(gelu_tanh(gate_proj(x)) * up_proj(x))``."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        has_bias: bool = False,
        gelu_variant: ttnn.GeluVariant = ttnn.GeluVariant.Tanh,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gelu_variant = gelu_variant
        self.gate_proj = LinearLayer(hidden_size, intermediate_size, has_bias=has_bias)
        self.up_proj = LinearLayer(hidden_size, intermediate_size, has_bias=has_bias)
        self.down_proj = LinearLayer(intermediate_size, hidden_size, has_bias=has_bias)

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        gate = ttml.ops.unary.gelu(self.gate_proj(x), variant=self.gelu_variant)
        up = self.up_proj(x)
        return self.down_proj(ttml.ops.binary.mul(gate, up))
