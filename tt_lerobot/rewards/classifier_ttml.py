"""Native Blackhole ``ttml`` backend for LeRobot's ``Classifier`` (``reward_classifier``, TSR-3).

Ports ``Classifier.classifier_head`` (``Linear -> LayerNorm -> ReLU -> Linear``) to Tenstorrent
Blackhole ``ttml`` with exact binary BCE-with-logits & multi-class CE losses, lossless
load/export, and drop-in inference attachment ``attach_tt_classifier(model)``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import ttml
import ttnn
from ttml.autograd import Function, FunctionContext
from ttml.modules import AbstractModuleBase, LinearLayer, Parameter

from tt_lerobot.models.model_utils import get_linear_merged, read_param_any_topology


def _upload_param(tensor: ttml.autograd.Tensor, arr: np.ndarray) -> None:
    uploaded = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(arr, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    )
    tensor.set_value(uploaded.get_value())


def _set_linear(layer: LinearLayer, weight: np.ndarray, bias: Optional[np.ndarray]) -> None:
    params = layer.parameters()
    w_key = next(k for k in params if k.endswith("weight"))
    _upload_param(params[w_key], weight[None, None, :, :])
    if bias is not None:
        b_key = next(k for k in params if k.endswith("bias"))
        _upload_param(params[b_key], bias[None, None, None, :])


class _BCEWithLogitsFunction(Function):
    """Exact numerically stable ``binary_cross_entropy_with_logits(logits, targets)`` in Blackhole ``ttml``."""

    @staticmethod
    def forward(ctx: FunctionContext, logits: ttml.autograd.Tensor, targets_np: np.ndarray, dp_mapper=None):
        lv = logits.get_value()
        mesh = ttml.maybe_mesh()
        if dp_mapper is not None and mesh is not None and mesh.num_devices() > 1:
            dev = ttml.autograd.AutoContext.get_instance().get_device()
            comp = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0)
            x = ttnn.to_torch(lv, mesh_composer=comp).float().reshape(-1)
            chips = int(mesh.shape[1])
        else:
            x = ttnn.to_torch(lv).float().reshape(-1)
            chips = 1
        y = torch.from_numpy(targets_np.reshape(-1).astype(np.float32))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x, y, reduction="mean")
        grad_x = (torch.sigmoid(x) - y) * (float(chips) / float(max(1, x.numel())))
        ctx.meta = (grad_x.numpy().reshape(-1, 1, 1, 1), dp_mapper)
        return ttml.autograd.Tensor.from_numpy(
            np.full((1, 1, 1, 1), float(loss.item()), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        ).get_value()

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor):
        grad_x_np, dp_mapper = ctx.meta
        g_scale = float(ttnn.to_torch(grad_output).float().reshape(-1)[0].item())
        return ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(grad_x_np * g_scale, dtype=np.float32),
            ttnn.Layout.TILE,
            ttnn.DataType.BFLOAT16,
            dp_mapper,
        ).get_value()


class RewardClassifierTTML(AbstractModuleBase):
    """Blackhole ``ttml`` mirror of ``lerobot.rewards.classifier.modeling_classifier.Classifier.classifier_head``."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.out_dim = 1 if self.num_classes == 2 else self.num_classes
        self.fc1 = LinearLayer(self.in_dim, self.hidden_dim, True)
        self.ln_w = Parameter(
            ttml.autograd.Tensor.from_numpy(np.ones((1, 1, 1, self.hidden_dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        )
        self.ln_b = Parameter(
            ttml.autograd.Tensor.from_numpy(np.zeros((1, 1, 1, self.hidden_dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        )
        self.fc2 = LinearLayer(self.hidden_dim, self.out_dim, True)

    @classmethod
    def from_classifier(cls, pt_clf) -> "RewardClassifierTTML":
        head = pt_clf.classifier_head
        return cls(
            in_dim=int(head[0].in_features),
            hidden_dim=int(head[0].out_features),
            num_classes=int(pt_clf.config.num_classes),
        )

    def load_from_classifier(self, pt_clf) -> None:
        head = pt_clf.classifier_head
        _set_linear(self.fc1, head[0].weight.detach().float().cpu().numpy(), head[0].bias.detach().float().cpu().numpy())
        _upload_param(self.ln_w.tensor, head[2].weight.detach().float().cpu().numpy()[None, None, None, :])
        _upload_param(self.ln_b.tensor, head[2].bias.detach().float().cpu().numpy()[None, None, None, :])
        _set_linear(self.fc2, head[4].weight.detach().float().cpu().numpy(), head[4].bias.detach().float().cpu().numpy())

    def export_to_classifier(self, pt_clf) -> None:
        head = pt_clf.classifier_head
        w1, b1 = get_linear_merged(self.fc1)
        w2, b2 = get_linear_merged(self.fc2)
        lnw = read_param_any_topology(self.ln_w.tensor)[0, 0, 0]
        lnb = read_param_any_topology(self.ln_b.tensor)[0, 0, 0]
        with torch.no_grad():
            head[0].weight.copy_(torch.from_numpy(w1).to(dtype=head[0].weight.dtype))
            head[0].bias.copy_(torch.from_numpy(b1).to(dtype=head[0].bias.dtype))
            head[2].weight.copy_(torch.from_numpy(lnw).to(dtype=head[2].weight.dtype))
            head[2].bias.copy_(torch.from_numpy(lnb).to(dtype=head[2].bias.dtype))
            head[4].weight.copy_(torch.from_numpy(w2).to(dtype=head[4].weight.dtype))
            head[4].bias.copy_(torch.from_numpy(b2).to(dtype=head[4].bias.dtype))

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def forward(self, features: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        """``[B, 1, 1, in_dim] -> [B, 1, 1, out_dim]``."""
        h = self.fc1(features)
        h = ttml.ops.layernorm.layernorm(h, self.ln_w.tensor, self.ln_b.tensor)
        h = ttml.ops.unary.relu(h)
        return self.fc2(h)


def classifier_train_step_ttml(
    tt_clf: RewardClassifierTTML,
    pt_clf,
    batch: Dict[str, torch.Tensor],
    *,
    dp_mapper=None,
) -> Tuple[ttml.autograd.Tensor, Dict[str, float]]:
    """Run frozen encoder + Blackhole ``ttml`` classifier head forward + exact BCE/CE loss."""
    images, labels = pt_clf.extract_images_and_labels(batch)
    with torch.no_grad():
        enc = torch.hstack(
            [pt_clf._get_encoder_output(x, k) for x, k in zip(images, pt_clf.image_keys, strict=True)]
        ).float().cpu().numpy()  # [B, in_dim]

    feat_tt = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(enc[:, None, None, :], dtype=np.float32),
        ttnn.Layout.TILE,
        ttnn.DataType.BFLOAT16,
        dp_mapper,
    )
    logits = tt_clf(feat_tt)  # [B, 1, 1, out_dim]
    labels_np = labels.detach().float().cpu().numpy()

    if tt_clf.num_classes == 2:
        loss = _BCEWithLogitsFunction.apply(logits, labels_np, dp_mapper)
    else:
        targets_u32 = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(labels_np.astype(np.uint32).reshape(-1, 1)),
            ttnn.Layout.ROW_MAJOR,
            ttnn.DataType.UINT32,
            dp_mapper,
        )
        loss = ttml.ops.loss.cross_entropy_loss(logits, targets_u32, ttml.ops.ReduceType.MEAN)
    return loss, {}


class TTRewardClassifierEngine:
    """Drop-in Blackhole ``ttml`` inference engine for unmodified ``Classifier``."""

    def __init__(self, pt_clf) -> None:
        self.pt_clf = pt_clf
        self.tt_clf = RewardClassifierTTML.from_classifier(pt_clf)
        self.tt_clf.load_from_classifier(pt_clf)
        self.tt_clf.eval()

    @torch.no_grad()
    def head_forward(self, encoder_outputs: torch.Tensor) -> torch.Tensor:
        x_np = np.ascontiguousarray(encoder_outputs.detach().float().cpu().numpy()[:, None, None, :], dtype=np.float32)
        with ttml.common.utils.no_grad():
            out_tt = self.tt_clf(ttml.autograd.Tensor.from_numpy(x_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16))
        out_np = out_tt.to_numpy(ttnn.DataType.FLOAT32)[:, 0, 0, :]
        return torch.from_numpy(np.array(out_np, dtype=np.float32, copy=True)).to(
            device=encoder_outputs.device, dtype=encoder_outputs.dtype
        )


def attach_tt_classifier(pt_clf) -> TTRewardClassifierEngine:
    """Attach Blackhole ``ttml`` head inference directly onto an unmodified ``Classifier``."""
    eng = TTRewardClassifierEngine(pt_clf)
    pt_clf.classifier_head.forward = eng.head_forward
    pt_clf._tt_classifier_engine = eng
    return eng
