"""Shared Blackhole ``ttml`` model utilities: topology-agnostic weight download, LoRA injection & merging, and universal FSDP."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    import ttml
    from ttml.modules import AbstractModuleBase


def mesh_data_axis(mesh=None) -> str:
    """Return the active data/shard mesh axis name (``'fsdp'`` or ``'dp'``)."""
    import ttml

    m = mesh if mesh is not None else ttml.maybe_mesh()
    if m is None:
        return "dp"
    names = getattr(m, "axis_names", ())
    return "fsdp" if "fsdp" in names else "dp"


def mesh_data_size(dp_mapper=None) -> int:
    """Return active DP/FSDP world size for ``dp_mapper`` (works for both ``dp`` and ``fsdp`` axes)."""
    import ttml

    if dp_mapper is None:
        return 1
    m = ttml.maybe_mesh()
    return int(m.shape[1]) if m is not None else 1


def read_param_any_topology(tensor: "ttml.autograd.Tensor") -> np.ndarray:
    """Download a parameter tensor cleanly across 1-chip, 4-chip DDP (replicated), and 4-chip FSDP (sharded)."""
    import ttml
    import ttnn

    mesh = ttml.maybe_mesh()
    if mesh is None or mesh.num_devices() <= 1:
        return np.array(tensor.to_numpy(ttnn.DataType.FLOAT32), dtype=np.float32, copy=True)

    dev = ttml.autograd.AutoContext.get_instance().get_device()
    try:
        placements = ttml.fsdp._get_placements(tensor)
    except Exception:
        placements = None

    if placements:
        shard_dims = [int(p.dim) for p in placements if isinstance(p, ttnn.PlacementShard)]
        if shard_dims:
            composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, shard_dims[0])
            return np.array(tensor.to_numpy(ttnn.DataType.FLOAT32, composer=composer), dtype=np.float32, copy=True)

    composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0)
    full = tensor.to_numpy(ttnn.DataType.FLOAT32, composer=composer)
    n_dev = int(mesh.num_devices())
    return np.array(full[: full.shape[0] // n_dev], dtype=np.float32, copy=True)


def get_linear_merged(layer: Any) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Read ``(weight [out, in], bias [out] | None)`` from a ``LinearLayer`` or ``LoraLinear`` (merging LoRA + unsharding FSDP)."""
    from ttml.modules import LoraLinear

    out_f = int(layer.out_features)
    in_f = int(layer.in_features)
    w_2d = read_param_any_topology(layer.weight.tensor).reshape(out_f, in_f)
    if isinstance(layer, LoraLinear):
        rank = int(layer.lora_A.tensor.shape()[-2])
        a = read_param_any_topology(layer.lora_A.tensor).reshape(rank, in_f)
        b = read_param_any_topology(layer.lora_B.tensor).reshape(out_f, rank)
        w_2d = w_2d + (b @ a) * float(layer.scaling)
    b_1d = None
    if getattr(layer, "bias", None) is not None:
        b_1d = read_param_any_topology(layer.bias.tensor).reshape(out_f)
    return w_2d.astype(np.float32), (b_1d.astype(np.float32) if b_1d is not None else None)


def apply_fsdp_to_model(
    model: "AbstractModuleBase",
    *,
    mesh_axis: str = "fsdp",
    reshard_after_forward: bool = True,
    replicate: Tuple[str, ...] = (r"bias$", r"layernorm\.weight$", r"norm\.weight$"),
) -> int:
    """Apply ``ttml.fsdp.fully_shard`` to any Blackhole ``ttml`` policy model.

    Uses the model's custom ``apply_fsdp`` when provided (e.g. ``PI05FlowMatchingTTML``),
    otherwise shards every tile-aligned ``LinearLayer`` whose ``out_features`` is divisible
    by ``32 * fsdp_size`` so every ported policy supports ``--parallelism.dp_shard=4``.
    """
    import ttml
    from ttml.modules import AbstractModuleBase, LinearLayer, LoraLinear

    if hasattr(model, "apply_fsdp") and callable(model.apply_fsdp):
        return int(model.apply_fsdp(mesh_axis=mesh_axis, reshard_after_forward=reshard_after_forward))

    mesh = ttml.mesh()
    fsdp_size = int(mesh.axis_size(mesh_axis))
    min_out = 32 * fsdp_size
    count = 0

    def _walk(mod: AbstractModuleBase) -> None:
        nonlocal count
        for _, child in list(mod.named_children()):
            if isinstance(child, LinearLayer) and not isinstance(child, LoraLinear):
                out_f = int(child.out_features)
                in_f = int(child.in_features)
                if out_f >= min_out and out_f % min_out == 0 and in_f % 32 == 0:
                    ttml.fsdp.fully_shard(
                        child,
                        mesh_axis=mesh_axis,
                        reshard_after_forward=reshard_after_forward,
                        replicate=replicate,
                    )
                    count += 1
            elif isinstance(child, AbstractModuleBase):
                _walk(child)

    _walk(model)
    return count


_DEFAULT_LORA_SPECS: dict[str, Tuple[List[str], List[str]]] = {
    "act": (
        [r"(encoder_layers|decoder_layers)\.\d+\.(self_attn|multihead_attn)\.(q_proj|v_proj)$"],
        ["action_head"],
    ),
    "diffusion": (
        [r"(down_res1|down_res2|mid_blocks|up_res1|up_res2)\.\d+\.cond_linear$"],
        ["final_proj"],
    ),
    "vqbet": (
        [r"blocks\.\d+\.(c_attn|c_proj)$"],
        ["lm_head"],
    ),
    "multi_task_dit": (
        [r"blocks\.\d+\.(qkv_proj|out_proj)$"],
        ["output_proj"],
    ),
    "xvla": (
        [r"blocks\.\d+\.(qkv|proj)$"],
        ["action_encoder", "action_decoder"],
    ),
    "vla_jepa": (
        [r"blocks\.\d+\.(to_q|to_k|to_v|to_out)$"],
        ["act_enc_1", "act_enc_2", "act_enc_3", "act_dec_1", "act_dec_2"],
    ),
    "g05": (
        [r"layers\.\d+\.(q_proj|k_proj|v_proj|o_proj)$"],
        ["input_proj", "output_proj"],
    ),
    "groot": (
        [r"blocks\.\d+\.(to_q|to_k|to_v|to_out)$"],
        ["state_enc_1", "state_enc_2", "act_enc_w1", "act_enc_w2", "act_enc_w3", "act_dec_1", "act_dec_2"],
    ),
    # Wave 1 — VLAs
    "pi0_fast": (
        [r"vlm_layers\.\d+\.(q_proj|k_proj|v_proj|o_proj)$"],
        ["vlm_norm", "lm_head"],
    ),
    "dm05": (
        [r"layers\.\d+\.(q_proj|k_proj|v_proj|o_proj)$"],
        ["action_in_proj", "action_out_proj"],
    ),
    "evo1": (
        [r"blocks\.\d+\.(q_proj|k_proj|v_proj|o_proj)$"],
        ["act_enc_1", "act_enc_2", "seq_pool_proj", "head_fc1", "head_fc2"],
    ),
    "molmoact2": (
        [r"blocks\.\d+\.(sa_qkv|sa_out|ca_q|ca_out)$"],
        ["action_embed", "final_linear"],
    ),
    "eo1": (
        [r"layers\.\d+\.(q_proj|v_proj)$"],
        ["action_in_proj", "action_time_mlp_in", "action_time_mlp_out", "action_out_layers", "norm"],
    ),
    # Wave 2 — Specialized VLAs
    "nat_vla": (
        [r"layers\.\d+\.(q_proj|v_proj|conv\.in_proj)$"],
        ["embedding_norm", "lm_head"],
    ),
    "wall_oss_05": (
        [r"layers\.\d+\.(qkv0|qkv1|o0|o1)$"],
        ["norm1", "action_proj_back"],
    ),
    "lingbot_vla_v2": (
        [r"layers\.\d+\.(q_proj|k_proj|v_proj|o_proj)$"],
        ["norm", "action_out_proj"],
    ),
    # Wave 3 — WAMs
    "lawam": (
        [r"blocks\.\d+\.(to_q|to_k|to_v|to_out)$"],
        ["act_enc_w1", "act_enc_w2", "act_dec_1", "act_dec_2"],
    ),
    "cosmos3_nano": (
        [r"layers\.\d+\.(q_proj_gen|k_proj_gen|v_proj_gen|o_proj_gen)$"],
        ["action2llm", "llm2action", "action_modality_embed", "norm_gen"],
    ),
    "cosmos3_edge": (
        [r"layers\.\d+\.(q_proj_gen|k_proj_gen|v_proj_gen|o_proj_gen)$"],
        ["action2llm", "llm2action", "action_modality_embed", "norm_gen"],
    ),
    "fastwam": (
        [r"action_blocks\.\d+\.(sa_q|sa_k|sa_v|sa_o)$"],
        ["action_encoder", "action_head"],
    ),
    "longwam": (
        [r"action_blocks\.\d+\.(attn1_q|attn1_k|attn1_v|attn1_o)$"],
        ["action_encoder", "action_head"],
    ),
    "lingbot_va": (
        [r"blocks\.\d+\.(attn1_q|attn1_k|attn1_v|attn1_o)$"],
        ["action_embedder", "action_proj_out"],
    ),
}


def inject_lora_to_model(
    model: "AbstractModuleBase",
    policy_type: str,
    *,
    rank: int,
    alpha: float = 16.0,
    target_modules: Optional[List[str]] = None,
    trainable_modules: Optional[List[str]] = None,
    lora_dropout: float = 0.0,
) -> "AbstractModuleBase":
    """Inject ``ttml.modules.LoraModel`` into any of the ported Blackhole policies."""
    from ttml.modules import LoraConfig, LoraModel

    if rank <= 0:
        return model
    if hasattr(model, "inject_vlm_lora") and callable(model.inject_vlm_lora):
        return model.inject_vlm_lora(
            rank=rank,
            alpha=alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
        )

    default_targets, default_trainable = _DEFAULT_LORA_SPECS.get(policy_type, ([r"proj$"], []))
    targets = list(target_modules) if target_modules else list(default_targets)
    trainable = list(trainable_modules) if trainable_modules is not None else list(default_trainable)
    lora_cfg = LoraConfig(
        rank=int(rank),
        alpha=float(alpha),
        target_modules=targets,
        trainable_modules=trainable,
        lora_dropout=float(lora_dropout),
    )
    return LoraModel(model, lora_cfg)
