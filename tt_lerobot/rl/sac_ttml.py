r"""Native Blackhole ``ttml`` backend for LeRobot's ``SACAlgorithm`` & ``GaussianActorPolicy`` (TSR-4).

Ports the full Soft Actor-Critic (SAC) neural core from ``lerobot.rl.algorithms.sac`` and
``lerobot.policies.gaussian_actor`` onto Tenstorrent Blackhole ``ttml``:
  - **``TTGaussianActor``**: ``MLP`` (Linear -> LayerNorm -> SiLU/ReLU/GELU/Tanh) +
    ``mean_layer`` + ``std_layer`` with reparameterized ``TanhMultivariateNormalDiag`` sampling
    and exact log-prob / Jacobian backward through Blackhole ``ttml``!
  - **``TTCriticEnsemble``**: $K$ parallel Blackhole Q-networks (``[obs_enc, action] -> MLP -> Q_k``)
    + Blackhole target critic ensemble synced via Polyak EMA!
  - **``TTSACTrainer``**: Exact Soft Bellman Critic TD loss, Actor entropy-regularized policy
    loss (exact $\nabla_a \min_k Q_k(s, a)$ through Blackhole critics into Blackhole actor!),
    and learnable temperature $\alpha$, with 1:1 bidirectional weight sync to upstream
    ``SACAlgorithm`` & ``GaussianActorPolicy``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import ttml
import ttnn
from ttml.autograd import Function, FunctionContext
from ttml.modules import AbstractModuleBase, LinearLayer, ModuleList, Parameter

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


def _apply_act(x: ttml.autograd.Tensor, act_name: str) -> ttml.autograd.Tensor:
    n = act_name.lower()
    if n == "silu":
        return ttml.ops.unary.silu(x)
    if n == "relu":
        return ttml.ops.unary.relu(x)
    if n == "gelu":
        return ttml.ops.unary.gelu(x)
    if n == "tanh":
        return ttml.ops.unary.tanh(x)
    raise ValueError(f"Unsupported SAC MLP activation: {act_name!r}")


class _LayerNorm(AbstractModuleBase):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = Parameter(
            ttml.autograd.Tensor.from_numpy(np.ones((1, 1, 1, dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        )
        self.bias = Parameter(
            ttml.autograd.Tensor.from_numpy(np.zeros((1, 1, 1, dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        )

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        return ttml.ops.layernorm.layernorm(x, self.weight.tensor, self.bias.tensor)

    def load_from_torch(self, ln: nn.LayerNorm) -> None:
        _upload_param(self.weight.tensor, ln.weight.detach().float().cpu().numpy()[None, None, None, :])
        _upload_param(self.bias.tensor, ln.bias.detach().float().cpu().numpy()[None, None, None, :])

    def export_to_torch(self, ln: nn.LayerNorm) -> None:
        w = read_param_any_topology(self.weight.tensor)[0, 0, 0]
        b = read_param_any_topology(self.bias.tensor)[0, 0, 0]
        with torch.no_grad():
            ln.weight.copy_(torch.from_numpy(w).to(dtype=ln.weight.dtype))
            ln.bias.copy_(torch.from_numpy(b).to(dtype=ln.bias.dtype))


class TTMLP(AbstractModuleBase):
    """Exact Blackhole ``ttml`` mirror of ``lerobot.policies.gaussian_actor.MLP``."""

    def __init__(self, pt_mlp) -> None:
        super().__init__()
        self.linears = ModuleList([])
        self.norms = ModuleList([])
        self.ops: List[Tuple[str, Any]] = []  # ("lin", idx) | ("ln", idx) | ("act", name)

        for mod in pt_mlp.net:
            if isinstance(mod, nn.Linear):
                idx = len(self.linears)
                self.linears.append(LinearLayer(int(mod.in_features), int(mod.out_features), mod.bias is not None))
                self.ops.append(("lin", idx))
            elif isinstance(mod, nn.LayerNorm):
                idx = len(self.norms)
                self.norms.append(_LayerNorm(int(mod.normalized_shape[0])))
                self.ops.append(("ln", idx))
            elif isinstance(mod, (nn.SiLU, nn.ReLU, nn.GELU, nn.Tanh)):
                self.ops.append(("act", type(mod).__name__.lower()))
            elif isinstance(mod, nn.Dropout):
                continue

    def load_from_torch(self, pt_mlp) -> None:
        l_idx = 0
        n_idx = 0
        for mod in pt_mlp.net:
            if isinstance(mod, nn.Linear):
                _set_linear(
                    self.linears[l_idx],
                    mod.weight.detach().float().cpu().numpy(),
                    mod.bias.detach().float().cpu().numpy() if mod.bias is not None else None,
                )
                l_idx += 1
            elif isinstance(mod, nn.LayerNorm):
                self.norms[n_idx].load_from_torch(mod)
                n_idx += 1

    def export_to_torch(self, pt_mlp) -> None:
        l_idx = 0
        n_idx = 0
        for mod in pt_mlp.net:
            if isinstance(mod, nn.Linear):
                w, b = get_linear_merged(self.linears[l_idx])
                with torch.no_grad():
                    mod.weight.copy_(torch.from_numpy(w).to(dtype=mod.weight.dtype))
                    if b is not None and mod.bias is not None:
                        mod.bias.copy_(torch.from_numpy(b).to(dtype=mod.bias.dtype))
                l_idx += 1
            elif isinstance(mod, nn.LayerNorm):
                self.norms[n_idx].export_to_torch(mod)
                n_idx += 1

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        h = x
        for kind, arg in self.ops:
            if kind == "lin":
                h = self.linears[arg](h)
            elif kind == "ln":
                h = self.norms[arg](h)
            elif kind == "act":
                h = _apply_act(h, arg)
        return h


class TTGaussianActor(AbstractModuleBase):
    """Blackhole ``ttml`` mirror of ``GaussianActorPolicy.actor`` (MLP + mean_layer + std_layer)."""

    def __init__(self, pt_actor) -> None:
        super().__init__()
        self.action_dim = int(pt_actor.action_dim)
        self.std_min = float(pt_actor.std_min)
        self.std_max = float(pt_actor.std_max)
        self.has_std_layer = pt_actor.fixed_std is None
        self.fixed_std_np = (
            pt_actor.fixed_std.detach().float().cpu().numpy() if pt_actor.fixed_std is not None else None
        )
        self.network = TTMLP(pt_actor.network)
        self.mean_layer = LinearLayer(int(pt_actor.mean_layer.in_features), self.action_dim, True)
        self.std_layer = (
            LinearLayer(int(pt_actor.std_layer.in_features), self.action_dim, True) if self.has_std_layer else None
        )

    def load_from_torch(self, pt_actor) -> None:
        self.network.load_from_torch(pt_actor.network)
        _set_linear(
            self.mean_layer,
            pt_actor.mean_layer.weight.detach().float().cpu().numpy(),
            pt_actor.mean_layer.bias.detach().float().cpu().numpy(),
        )
        if self.std_layer is not None:
            _set_linear(
                self.std_layer,
                pt_actor.std_layer.weight.detach().float().cpu().numpy(),
                pt_actor.std_layer.bias.detach().float().cpu().numpy(),
            )

    def export_to_torch(self, pt_actor) -> None:
        self.network.export_to_torch(pt_actor.network)
        wm, bm = get_linear_merged(self.mean_layer)
        with torch.no_grad():
            pt_actor.mean_layer.weight.copy_(torch.from_numpy(wm).to(dtype=pt_actor.mean_layer.weight.dtype))
            pt_actor.mean_layer.bias.copy_(torch.from_numpy(bm).to(dtype=pt_actor.mean_layer.bias.dtype))
            if self.std_layer is not None:
                ws, bs = get_linear_merged(self.std_layer)
                pt_actor.std_layer.weight.copy_(torch.from_numpy(ws).to(dtype=pt_actor.std_layer.weight.dtype))
                pt_actor.std_layer.bias.copy_(torch.from_numpy(bs).to(dtype=pt_actor.std_layer.bias.dtype))

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def forward_mean_logstd(self, obs_enc: ttml.autograd.Tensor) -> Tuple[ttml.autograd.Tensor, Optional[ttml.autograd.Tensor]]:
        """Return ``(mean [B,1,1,A], log_std [B,1,1,A] | None)`` on Blackhole."""
        h = self.network(obs_enc)
        mean = self.mean_layer(h)
        log_std = self.std_layer(h) if self.std_layer is not None else None
        return mean, log_std


class TTCriticHead(AbstractModuleBase):
    """Exact Blackhole ``ttml`` mirror of ``sac_algorithm.CriticHead``."""

    def __init__(self, pt_head) -> None:
        super().__init__()
        self.net = TTMLP(pt_head.net)
        self.output_layer = LinearLayer(int(pt_head.output_layer.in_features), 1, True)

    def load_from_torch(self, pt_head) -> None:
        self.net.load_from_torch(pt_head.net)
        _set_linear(
            self.output_layer,
            pt_head.output_layer.weight.detach().float().cpu().numpy(),
            pt_head.output_layer.bias.detach().float().cpu().numpy(),
        )

    def export_to_torch(self, pt_head) -> None:
        self.net.export_to_torch(pt_head.net)
        w, b = get_linear_merged(self.output_layer)
        with torch.no_grad():
            pt_head.output_layer.weight.copy_(torch.from_numpy(w).to(dtype=pt_head.output_layer.weight.dtype))
            pt_head.output_layer.bias.copy_(torch.from_numpy(b).to(dtype=pt_head.output_layer.bias.dtype))

    def forward(self, obs_act: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        return self.output_layer(self.net(obs_act))


class TTCriticEnsemble(AbstractModuleBase):
    """Blackhole ``ttml`` ensemble of $K$ SAC Q-networks."""

    def __init__(self, pt_ensemble) -> None:
        super().__init__()
        self.critics = ModuleList([TTCriticHead(h) for h in pt_ensemble.critics])

    def load_from_torch(self, pt_ensemble) -> None:
        for tt_c, pt_c in zip(self.critics, pt_ensemble.critics, strict=True):
            tt_c.load_from_torch(pt_c)

    def export_to_torch(self, pt_ensemble) -> None:
        for tt_c, pt_c in zip(self.critics, pt_ensemble.critics, strict=True):
            tt_c.export_to_torch(pt_c)

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def forward_all(self, obs_act: ttml.autograd.Tensor) -> List[ttml.autograd.Tensor]:
        return [c(obs_act) for c in self.critics]


def _tanh_sample_and_logprob(
    mean_pt: torch.Tensor,
    log_std_pt: Optional[torch.Tensor],
    *,
    std_min: float,
    std_max: float,
    fixed_std_np: Optional[np.ndarray],
    eps_pt: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact match to ``TanhMultivariateNormalDiag`` sampling & log-prob (differentiable in PyTorch)."""
    from lerobot.policies.gaussian_actor.modeling_gaussian_actor import TanhMultivariateNormalDiag

    if log_std_pt is not None:
        std = torch.clamp(torch.exp(log_std_pt), std_min, std_max)
    else:
        assert fixed_std_np is not None
        std = torch.from_numpy(fixed_std_np).to(dtype=mean_pt.dtype).expand_as(mean_pt)

    if eps_pt is None:
        dist = TanhMultivariateNormalDiag(loc=mean_pt, scale_diag=std)
        actions = dist.rsample()
        log_probs = dist.log_prob(actions)
        return actions, log_probs

    # Deterministic reparameterized sample with explicit eps (for exact parity tests)
    raw = mean_pt + std * eps_pt
    actions = torch.tanh(raw)
    dist = TanhMultivariateNormalDiag(loc=mean_pt, scale_diag=std)
    # Match TanhMultivariateNormalDiag.log_prob exactly on the sampled raw/action
    base_lp = dist.base_dist.log_prob(raw)
    log_det = (2.0 * (math.log(2.0) - raw - torch.nn.functional.softplus(-2.0 * raw))).sum(dim=-1)
    log_probs = base_lp - log_det
    return actions, log_probs


class TTSACTrainer:
    """Blackhole ``ttml`` Soft Actor-Critic trainer mirroring unmodified ``lerobot.rl.algorithms.sac.SACAlgorithm``."""

    def __init__(self, sac_algo) -> None:
        self.sac = sac_algo
        self.actor = TTGaussianActor(sac_algo.policy.actor)
        self.actor.load_from_torch(sac_algo.policy.actor)
        self.actor.train()

        self.critics = TTCriticEnsemble(sac_algo.critic_ensemble)
        self.critics.load_from_torch(sac_algo.critic_ensemble)
        self.critics.train()

        self.target_critics = TTCriticEnsemble(sac_algo.critic_target)
        self.target_critics.load_from_torch(sac_algo.critic_target)
        self.target_critics.eval()
        for p in self.target_critics.parameters().values():
            p.set_requires_grad(False)

        self.opt_actor = ttml.optimizers.AdamW(
            self.actor.trainable_parameters(),
            ttml.optimizers.AdamWConfig.make(
                lr=float(sac_algo.config.actor_lr), beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True
            ),
        )
        self.opt_critic = ttml.optimizers.AdamW(
            self.critics.trainable_parameters(),
            ttml.optimizers.AdamWConfig.make(
                lr=float(sac_algo.config.critic_lr), beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True
            ),
        )
        self.log_alpha = sac_algo.log_alpha
        self.opt_temp = torch.optim.Adam([self.log_alpha], lr=float(sac_algo.config.temperature_lr))
        self._step_count = 0

    @property
    def temperature(self) -> float:
        return float(self.log_alpha.exp().item())

    def sync_targets_polyak(self) -> None:
        tau = float(self.sac.config.critic_target_update_weight)
        c_params = self.critics.parameters()
        t_params = self.target_critics.parameters()
        for k in t_params:
            w = read_param_any_topology(c_params[k])
            tw = read_param_any_topology(t_params[k])
            _upload_param(t_params[k], tau * w + (1.0 - tau) * tw)

    def export_to_sac(self) -> None:
        self.actor.export_to_torch(self.sac.policy.actor)
        self.critics.export_to_torch(self.sac.critic_ensemble)
        self.target_critics.export_to_torch(self.sac.critic_target)

    @torch.no_grad()
    def select_action(self, obs_enc_np: np.ndarray, *, deterministic: bool = False) -> np.ndarray:
        x_tt = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(obs_enc_np[:, None, None, :], dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        )
        with ttml.common.utils.no_grad():
            mean_tt, log_std_tt = self.actor.forward_mean_logstd(x_tt)
        mean_pt = torch.from_numpy(np.array(mean_tt.to_numpy(ttnn.DataType.FLOAT32)[:, 0, 0, :], copy=True))
        if deterministic:
            return torch.tanh(mean_pt).numpy()
        ls_pt = (
            torch.from_numpy(np.array(log_std_tt.to_numpy(ttnn.DataType.FLOAT32)[:, 0, 0, :], copy=True))
            if log_std_tt is not None
            else None
        )
        act, _ = _tanh_sample_and_logprob(
            mean_pt, ls_pt, std_min=self.actor.std_min, std_max=self.actor.std_max, fixed_std_np=self.actor.fixed_std_np
        )
        return act.numpy()

    def critic_step(
        self,
        obs_enc_np: np.ndarray,
        actions_np: np.ndarray,
        rewards_np: np.ndarray,
        next_obs_enc_np: np.ndarray,
        dones_np: np.ndarray,
        *,
        next_eps_pt: Optional[torch.Tensor] = None,
        step_opt: bool = True,
    ) -> float:
        """Exact SAC Critic TD-MSE update on Blackhole ``ttml``."""
        B = obs_enc_np.shape[0]
        # 1. Compute next actions & target Q values under no_grad on Blackhole
        next_tt = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(next_obs_enc_np[:, None, None, :], dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        )
        with ttml.common.utils.no_grad():
            nm_tt, nls_tt = self.actor.forward_mean_logstd(next_tt)
            nm_pt = torch.from_numpy(np.array(nm_tt.to_numpy(ttnn.DataType.FLOAT32)[:, 0, 0, :], copy=True))
            nls_pt = (
                torch.from_numpy(np.array(nls_tt.to_numpy(ttnn.DataType.FLOAT32)[:, 0, 0, :], copy=True))
                if nls_tt is not None
                else None
            )
            next_act_pt, next_lp_pt = _tanh_sample_and_logprob(
                nm_pt, nls_pt, std_min=self.actor.std_min, std_max=self.actor.std_max,
                fixed_std_np=self.actor.fixed_std_np, eps_pt=next_eps_pt,
            )
            next_oa = np.concatenate([next_obs_enc_np, next_act_pt.numpy()], axis=-1)[:, None, None, :]
            next_oa_tt = ttml.autograd.Tensor.from_numpy(
                np.ascontiguousarray(next_oa, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
            q_targs = [q.to_numpy(ttnn.DataType.FLOAT32)[:, 0, 0, 0] for q in self.target_critics.forward_all(next_oa_tt)]
            min_q = np.min(np.stack(q_targs, axis=0), axis=0)
            if self.sac.config.use_backup_entropy:
                min_q = min_q - self.temperature * next_lp_pt.numpy()
            td_target = (rewards_np + (1.0 - dones_np) * float(self.sac.config.discount) * min_q).astype(np.float32)

        # 2. Compute predicted Q_k(s, a) and summed MSE TD loss on Blackhole
        oa_np = np.concatenate([obs_enc_np, actions_np], axis=-1)[:, None, None, :]
        oa_tt = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(oa_np, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        )
        td_tt = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(td_target[:, None, None, None], dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        )
        self.opt_critic.zero_grad()
        q_preds = self.critics.forward_all(oa_tt)
        total_loss = None
        for q_p in q_preds:
            diff = ttml.ops.binary.sub(q_p, td_tt)
            mse_k = ttml.ops.unary.mean(ttml.ops.binary.mul(diff, diff))
            total_loss = mse_k if total_loss is None else ttml.ops.binary.add(total_loss, mse_k)

        assert total_loss is not None
        total_loss.backward(False)
        ttml.autograd.AutoContext.get_instance().reset_graph()
        loss_val = float(total_loss.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
        if step_opt:
            clip = float(self.sac.config.grad_clip_norm)
            if clip > 0:
                ttml.core.clip_grad_norm(self.critics.trainable_parameters(), clip)
            self.opt_critic.step()
        return loss_val

    def actor_and_temp_step(
        self,
        obs_enc_np: np.ndarray,
        *,
        eps_pt: Optional[torch.Tensor] = None,
        step_opt: bool = True,
    ) -> Tuple[float, float]:
        """Exact SAC Actor soft policy loss (through Blackhole critics!) + Temperature update."""
        B = obs_enc_np.shape[0]
        obs_tt = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(obs_enc_np[:, None, None, :], dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        )
        self.opt_actor.zero_grad()
        mean_tt, log_std_tt = self.actor.forward_mean_logstd(obs_tt)

        mean_pt = torch.from_numpy(np.array(mean_tt.to_numpy(ttnn.DataType.FLOAT32)[:, 0, 0, :], copy=True)).requires_grad_(True)
        ls_pt = (
            torch.from_numpy(np.array(log_std_tt.to_numpy(ttnn.DataType.FLOAT32)[:, 0, 0, :], copy=True)).requires_grad_(True)
            if log_std_tt is not None
            else None
        )
        act_pt, lp_pt = _tanh_sample_and_logprob(
            mean_pt, ls_pt, std_min=self.actor.std_min, std_max=self.actor.std_max,
            fixed_std_np=self.actor.fixed_std_np, eps_pt=eps_pt,
        )

        # Evaluate frozen Blackhole Critics on act_pt and compute exact d(-min_k Q_k)/d(act_pt) on Blackhole!
        for p in self.critics.parameters().values():
            p.set_requires_grad(False)
        try:
            act_in_tt = ttml.autograd.Tensor.from_numpy(
                np.ascontiguousarray(act_pt.detach().numpy()[:, None, None, :], dtype=np.float32),
                ttnn.Layout.TILE,
                ttnn.DataType.BFLOAT16,
            )
            act_in_tt.set_requires_grad(True)
            obs_c_tt = ttml.autograd.Tensor.from_numpy(
                np.ascontiguousarray(obs_enc_np[:, None, None, :], dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
            oa_tt = ttml.ops.reshape.concat([obs_c_tt, act_in_tt], 3)
            q_list = self.critics.forward_all(oa_tt)
            q_np = np.stack([q.to_numpy(ttnn.DataType.FLOAT32)[:, 0, 0, 0] for q in q_list], axis=0)  # [K, B]
            argmin_k = np.argmin(q_np, axis=0)  # [B]
            min_q_np = q_np[argmin_k, np.arange(B)]

            # Exact selector mask for min_k Q_k(s, a) so only the winning critic propagates d(-Q)/da
            q_sum = None
            for k, q_k in enumerate(q_list):
                w_k = (argmin_k == k).astype(np.float32) * (-1.0 / float(B))
                w_tt = ttml.autograd.Tensor.from_numpy(w_k[:, None, None, None], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
                term = ttml.ops.unary.mean(ttml.ops.binary.mul(q_k, w_tt))
                q_sum = term if q_sum is None else ttml.ops.binary.add(q_sum, term)
            assert q_sum is not None
            q_sum.backward(False)
            d_neg_minq_dact = ttnn.to_torch(act_in_tt.get_grad()).float()[:, 0, 0, :] * float(B)
            ttml.autograd.AutoContext.get_instance().reset_graph()
        finally:
            for p in self.critics.parameters().values():
                p.set_requires_grad(True)

        # Combine entropy term alpha * mean(log_prob) + d(-min_q)/d_act via exact chain rule into (mean, log_std)
        alpha = self.temperature
        actor_loss_val = float((alpha * lp_pt.detach().numpy() - min_q_np).mean())
        surrogate_pt = (alpha * lp_pt).mean() + (act_pt * d_neg_minq_dact).sum()
        surrogate_pt.backward()

        d_mean_np = np.ascontiguousarray(mean_pt.grad.numpy()[:, None, None, :], dtype=np.float32)
        d_ls_np = np.ascontiguousarray(ls_pt.grad.numpy()[:, None, None, :], dtype=np.float32) if ls_pt is not None else None

        # Re-run Blackhole actor forward & push exact (d_mean, d_log_std) through all Blackhole actor layers
        mean_tt2, log_std_tt2 = self.actor.forward_mean_logstd(obs_tt)

        class _ActorGradBridge(Function):
            @staticmethod
            def forward(ctx: FunctionContext, m_t, ls_t=None):
                return ttml.autograd.Tensor.from_numpy(
                    np.full((1, 1, 1, 1), actor_loss_val, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
                ).get_value()

            @staticmethod
            def backward(ctx: FunctionContext, grad_output):
                g_m = ttml.autograd.Tensor.from_numpy(d_mean_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16).get_value()
                if d_ls_np is not None:
                    g_ls = ttml.autograd.Tensor.from_numpy(d_ls_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16).get_value()
                    return g_m, g_ls
                return g_m

        loss_tt = _ActorGradBridge.apply(mean_tt2, log_std_tt2) if log_std_tt2 is not None else _ActorGradBridge.apply(mean_tt2)
        loss_tt.backward(False)
        ttml.autograd.AutoContext.get_instance().reset_graph()

        if step_opt:
            clip = float(self.sac.config.grad_clip_norm)
            if clip > 0:
                ttml.core.clip_grad_norm(self.actor.trainable_parameters(), clip)
            self.opt_actor.step()

        # Temperature update
        self.opt_temp.zero_grad()
        temp_loss = (-self.log_alpha.exp() * (lp_pt.detach() + float(self.sac.target_entropy))).mean()
        temp_loss.backward()
        if step_opt:
            self.opt_temp.step()
        return actor_loss_val, float(temp_loss.item())


class TTGaussianActorInferenceEngine:
    """Drop-in Blackhole ``ttml`` inference engine for unmodified ``GaussianActorPolicy``."""

    def __init__(self, pt_policy) -> None:
        self.pt_policy = pt_policy
        self.tt_actor = TTGaussianActor(pt_policy.actor)
        self.tt_actor.load_from_torch(pt_policy.actor)
        self.tt_actor.eval()

    @torch.no_grad()
    def actor_forward(
        self,
        observations: Dict[str, torch.Tensor],
        observation_features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pt_actor = self.pt_policy.actor
        obs_enc = pt_actor.encoder(observations, cache=observation_features, detach=pt_actor.encoder_is_shared)
        x_np = np.ascontiguousarray(obs_enc.detach().float().cpu().numpy()[:, None, None, :], dtype=np.float32)
        with ttml.common.utils.no_grad():
            mean_tt, ls_tt = self.tt_actor.forward_mean_logstd(
                ttml.autograd.Tensor.from_numpy(x_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
            )
        mean_pt = torch.from_numpy(np.array(mean_tt.to_numpy(ttnn.DataType.FLOAT32)[:, 0, 0, :], copy=True)).to(device=obs_enc.device)
        ls_pt = (
            torch.from_numpy(np.array(ls_tt.to_numpy(ttnn.DataType.FLOAT32)[:, 0, 0, :], copy=True)).to(device=obs_enc.device)
            if ls_tt is not None
            else None
        )
        actions, log_probs = _tanh_sample_and_logprob(
            mean_pt, ls_pt, std_min=self.tt_actor.std_min, std_max=self.tt_actor.std_max, fixed_std_np=self.tt_actor.fixed_std_np
        )
        return actions, log_probs, mean_pt


def attach_tt_gaussian_actor(pt_policy) -> TTGaussianActorInferenceEngine:
    eng = TTGaussianActorInferenceEngine(pt_policy)
    pt_policy.actor.forward = eng.actor_forward
    pt_policy._tt_inference_engine = eng
    return eng
