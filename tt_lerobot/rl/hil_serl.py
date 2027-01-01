"""gRPC Distributed HIL-SERL Learner & Actor on Tenstorrent Blackhole ``ttml`` (Track 4C).

Wire-compatible with upstream ``lerobot.rl.learner_service.LearnerService`` and
``lerobot.transport.services_pb2(_grpc)``:
  - **``TTHILSERLLearner``** (``tt-lerobot-rl-learner``):
    Hosts the gRPC ``LearnerService`` (``Ready``, ``StreamParameters``, ``SendTransitions``,
    ``SendInteractions``), ingests actor rollout transitions + human interventions into an
    online/offline balanced HIL-SERL replay buffer, optionally relabels rewards via Blackhole
    ``RewardClassifierTTML``, runs native Blackhole ``TTSACTrainer`` (``TTGaussianActor`` +
    ``TTCriticEnsemble`` + Polyak target EMA + learnable temperature), and streams updated
    policy weights back to connected actors.
  - **``TTHILSERLActor``** (``tt-lerobot-rl-actor``):
    Connects to the gRPC learner (``Ready``), streams updated actor weights continuously on a
    background thread (``StreamParameters``), executes environment rollouts with optional
    Human-in-the-Loop (HIL) intervention overrides, and pushes transition batches
    (``SendTransitions``) and episode interaction summaries (``SendInteractions``).
"""

from __future__ import annotations

import argparse
import io
import json
import queue
import threading
import time
from concurrent import futures
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch


def transitions_to_bytes(transitions: List[Dict[str, Any]]) -> bytes:
    """Serialize a list of upstream-compatible ``Transition`` dicts (matches ``bytes_to_transitions``)."""
    buf = io.BytesIO()
    torch.save(transitions, buf)
    return buf.getvalue()


class HILSERLReplayBuffer:
    """Thread-safe ring replay buffer supporting HIL-SERL online + intervention/offline sampling."""

    def __init__(self, obs_dim: int, action_dim: int, capacity: int = 100_000) -> None:
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rew = np.zeros((capacity,), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros((capacity,), dtype=np.float32)
        self.is_intervention = np.zeros((capacity,), dtype=bool)
        self._ptr = 0
        self._size = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return self._size

    def add(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: float,
        next_obs: np.ndarray,
        done: bool,
        *,
        is_intervention: bool = False,
    ) -> None:
        with self._lock:
            idx = self._ptr
            self.obs[idx] = np.asarray(obs, dtype=np.float32).reshape(self.obs_dim)
            self.act[idx] = np.asarray(act, dtype=np.float32).reshape(self.action_dim)
            self.rew[idx] = float(rew)
            self.next_obs[idx] = np.asarray(next_obs, dtype=np.float32).reshape(self.obs_dim)
            self.done[idx] = 1.0 if done else 0.0
            self.is_intervention[idx] = bool(is_intervention)
            self._ptr = (self._ptr + 1) % self.capacity
            self._size = min(self._size + 1, self.capacity)

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with self._lock:
            if self._size == 0:
                raise RuntimeError("Cannot sample from empty replay buffer")
            idx = rng.integers(0, self._size, size=batch_size)
            return (
                self.obs[idx].copy(),
                self.act[idx].copy(),
                self.rew[idx].copy(),
                self.next_obs[idx].copy(),
                self.done[idx].copy(),
            )


def build_default_sac_algorithm(
    obs_dim: int,
    action_dim: int,
    *,
    hidden_dim: int = 64,
    num_critics: int = 2,
    actor_lr: float = 3e-4,
    critic_lr: float = 3e-4,
    temperature_lr: float = 3e-4,
    discount: float = 0.99,
    tau: float = 0.005,
    utd_ratio: int = 1,
):
    """Instantiate an upstream ``SACAlgorithm`` + ``GaussianActorPolicy`` for state-vector HIL-SERL."""
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.gaussian_actor.configuration_gaussian_actor import GaussianActorConfig
    from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy
    from lerobot.rl.algorithms.sac.configuration_sac import SACAlgorithmConfig
    from lerobot.rl.algorithms.sac.sac_algorithm import SACAlgorithm
    from lerobot.utils.constants import ACTION, OBS_STATE

    actor_cfg = GaussianActorConfig(
        input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(obs_dim,))},
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,))},
        device="cpu",
        push_to_hub=False,
    )
    actor_cfg.actor_network_kwargs.hidden_dims = [hidden_dim, hidden_dim]
    actor_policy = GaussianActorPolicy(actor_cfg).float()
    sac_cfg = SACAlgorithmConfig(
        policy_config=actor_cfg,
        num_critics=num_critics,
        actor_lr=actor_lr,
        critic_lr=critic_lr,
        temperature_lr=temperature_lr,
        discount=discount,
        critic_target_update_weight=tau,
        utd_ratio=utd_ratio,
    )
    sac_cfg.critic_network_kwargs.hidden_dims = [hidden_dim, hidden_dim]
    return SACAlgorithm(actor_policy, sac_cfg)


def _extract_state_vec(state_dict: Dict[str, Any], obs_dim: int) -> np.ndarray:
    from lerobot.utils.constants import OBS_STATE

    if OBS_STATE in state_dict:
        arr = np.asarray(state_dict[OBS_STATE], dtype=np.float32).reshape(-1)
    else:
        first_val = next(iter(state_dict.values()))
        arr = np.asarray(first_val, dtype=np.float32).reshape(-1)
    if arr.shape[0] == obs_dim:
        return arr
    out = np.zeros((obs_dim,), dtype=np.float32)
    n = min(obs_dim, arr.shape[0])
    out[:n] = arr[:n]
    return out


@dataclass
class HILSERLLearnerConfig:
    host: str = "127.0.0.1"
    port: int = 50051
    obs_dim: int = 8
    action_dim: int = 2
    hidden_dim: int = 64
    num_critics: int = 2
    batch_size: int = 32
    online_steps: int = 50
    min_buffer_size: int = 32
    push_freq: int = 5
    seconds_between_pushes: float = 0.05
    utd_ratio: int = 1
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    temperature_lr: float = 3e-4
    discount: float = 0.99
    tau: float = 0.005
    buffer_capacity: int = 100_000
    demo_mix_ratio: float = 0.5
    output_dir: str = "outputs/hil_serl_learner"
    seed: int = 42


class TTHILSERLLearner:
    """Blackhole ``ttml`` gRPC HIL-SERL Learner hosting upstream ``LearnerService``."""

    def __init__(
        self,
        cfg: HILSERLLearnerConfig,
        *,
        sac_algo: Any = None,
        reward_classifier: Any = None,
    ) -> None:
        self.cfg = cfg
        self.sac_algo = sac_algo or build_default_sac_algorithm(
            cfg.obs_dim,
            cfg.action_dim,
            hidden_dim=cfg.hidden_dim,
            num_critics=cfg.num_critics,
            actor_lr=cfg.actor_lr,
            critic_lr=cfg.critic_lr,
            temperature_lr=cfg.temperature_lr,
            discount=cfg.discount,
            tau=cfg.tau,
            utd_ratio=cfg.utd_ratio,
        )
        self.reward_classifier = reward_classifier
        self.online_buffer = HILSERLReplayBuffer(cfg.obs_dim, cfg.action_dim, capacity=cfg.buffer_capacity)
        self.offline_buffer = HILSERLReplayBuffer(cfg.obs_dim, cfg.action_dim, capacity=cfg.buffer_capacity)

        self.shutdown_event = threading.Event()
        self.parameters_queue: "queue.Queue[bytes]" = queue.Queue(maxsize=4)
        self.transition_queue: "queue.Queue[bytes]" = queue.Queue()
        self.interaction_queue: "queue.Queue[bytes]" = queue.Queue()
        self._server: Any = None
        self.bound_port: int = int(cfg.port)
        self.received_transitions: int = 0
        self.received_interventions: int = 0
        self.received_interactions: List[Dict[str, Any]] = []
        self.param_pushes: int = 0
        self.metrics_history: List[Dict[str, Any]] = []

    def start_grpc_server(self) -> int:
        """Start the upstream wire-compatible gRPC ``LearnerService`` server and return bound port."""
        import grpc
        from lerobot.rl.learner_service import LearnerService, MAX_WORKERS
        from lerobot.transport import services_pb2_grpc
        from lerobot.transport.utils import MAX_MESSAGE_SIZE

        service = LearnerService(
            shutdown_event=self.shutdown_event,
            parameters_queue=self.parameters_queue,
            seconds_between_pushes=float(self.cfg.seconds_between_pushes),
            transition_queue=self.transition_queue,
            interaction_message_queue=self.interaction_queue,
            queue_get_timeout=0.05,
        )
        self._server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=max(MAX_WORKERS, 6)),
            options=[
                ("grpc.max_receive_message_length", MAX_MESSAGE_SIZE),
                ("grpc.max_send_message_length", MAX_MESSAGE_SIZE),
            ],
        )
        services_pb2_grpc.add_LearnerServiceServicer_to_server(service, self._server)
        self.bound_port = int(self._server.add_insecure_port(f"{self.cfg.host}:{self.cfg.port}"))
        if self.bound_port <= 0:
            raise RuntimeError(f"Failed to bind gRPC LearnerService on {self.cfg.host}:{self.cfg.port}")
        self._server.start()
        return self.bound_port

    def stop_grpc_server(self, grace: float = 2.0) -> None:
        self.shutdown_event.set()
        if self._server is not None:
            self._server.stop(grace).wait()
            self._server = None

    def _drain_incoming(self) -> int:
        from lerobot.transport.utils import bytes_to_python_object, bytes_to_transitions

        added = 0
        while True:
            try:
                raw = self.transition_queue.get_nowait()
            except queue.Empty:
                break
            transitions = bytes_to_transitions(raw)
            for tr in transitions:
                obs_v = _extract_state_vec(tr["state"], self.cfg.obs_dim)
                next_v = _extract_state_vec(tr["next_state"], self.cfg.obs_dim)
                act_v = np.asarray(tr["action"], dtype=np.float32).reshape(self.cfg.action_dim)
                rew = float(tr["reward"])
                done = bool(tr.get("done", False))
                comp = tr.get("complementary_info") or {}
                is_int = bool(comp.get("is_intervention", False))
                if self.reward_classifier is not None:
                    rew = float(self.reward_classifier.score_state(next_v))
                self.online_buffer.add(obs_v, act_v, rew, next_v, done, is_intervention=is_int)
                if is_int:
                    self.offline_buffer.add(obs_v, act_v, rew, next_v, done, is_intervention=True)
                    self.received_interventions += 1
                self.received_transitions += 1
                added += 1

        while True:
            try:
                raw_i = self.interaction_queue.get_nowait()
            except queue.Empty:
                break
            try:
                self.received_interactions.append(bytes_to_python_object(raw_i))
            except Exception:
                pass
        return added

    def _enqueue_actor_params(self) -> None:
        from lerobot.transport.utils import state_to_bytes

        sd = {k: v.detach().cpu() for k, v in self.sac_algo.policy.actor.state_dict().items()}
        payload = state_to_bytes(sd)
        while not self.parameters_queue.empty():
            try:
                self.parameters_queue.get_nowait()
            except queue.Empty:
                break
        self.parameters_queue.put(payload)
        self.param_pushes += 1

    def _sample_batch(
        self, batch_size: int, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if len(self.offline_buffer) >= max(4, batch_size // 2) and self.cfg.demo_mix_ratio > 0.0:
            n_off = max(1, min(batch_size - 1, int(round(batch_size * self.cfg.demo_mix_ratio))))
            n_on = batch_size - n_off
            b1 = self.online_buffer.sample(n_on, rng)
            b2 = self.offline_buffer.sample(n_off, rng)
            return tuple(np.concatenate([x, y], axis=0) for x, y in zip(b1, b2, strict=True))  # type: ignore[return-value]
        return self.online_buffer.sample(batch_size, rng)

    def run(self, *, manage_device: bool = True, timeout_s: float = 120.0) -> Dict[str, Any]:
        """Run the Blackhole ``TTSACTrainer`` learner loop until ``online_steps`` updates finish."""
        import ttml
        from tt_lerobot.rl.sac_ttml import TTSACTrainer

        rng = np.random.default_rng(self.cfg.seed)
        out_dir = Path(self.cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = out_dir / "metrics.jsonl"

        started_here = False
        if self._server is None:
            self.start_grpc_server()
            started_here = True

        if manage_device:
            ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
        try:
            trainer = TTSACTrainer(self.sac_algo)
            trainer.export_to_sac()
            self._enqueue_actor_params()

            t0 = time.perf_counter()
            step = 0
            while step < self.cfg.online_steps and not self.shutdown_event.is_set():
                self._drain_incoming()
                if len(self.online_buffer) < self.cfg.min_buffer_size:
                    if time.perf_counter() - t0 > timeout_s:
                        raise TimeoutError(
                            f"HIL-SERL learner timed out waiting for {self.cfg.min_buffer_size} transitions "
                            f"(got {len(self.online_buffer)})"
                        )
                    time.sleep(0.01)
                    continue

                critic_loss = 0.0
                for _ in range(max(1, int(self.cfg.utd_ratio))):
                    obs_b, act_b, rew_b, next_b, done_b = self._sample_batch(self.cfg.batch_size, rng)
                    from lerobot.utils.constants import OBS_STATE

                    with torch.no_grad():
                        obs_enc = (
                            self.sac_algo.policy.encoder_critic({OBS_STATE: torch.from_numpy(obs_b)})
                            .detach()
                            .float()
                            .cpu()
                            .numpy()
                        )
                        next_enc = (
                            self.sac_algo.policy.encoder_critic({OBS_STATE: torch.from_numpy(next_b)})
                            .detach()
                            .float()
                            .cpu()
                            .numpy()
                        )
                    critic_loss = trainer.critic_step(obs_enc, act_b, rew_b, next_enc, done_b)
                    trainer.sync_targets_polyak()

                actor_loss, temp_loss = trainer.actor_and_temp_step(obs_enc)
                step += 1

                rec = {
                    "step": step,
                    "critic_loss": round(float(critic_loss), 6),
                    "actor_loss": round(float(actor_loss), 6),
                    "temp_loss": round(float(temp_loss), 6),
                    "temperature": round(float(trainer.temperature), 6),
                    "online_buffer": len(self.online_buffer),
                    "offline_buffer": len(self.offline_buffer),
                    "received_transitions": self.received_transitions,
                    "received_interventions": self.received_interventions,
                }
                self.metrics_history.append(rec)
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")

                if step % max(1, int(self.cfg.push_freq)) == 0 or step == self.cfg.online_steps:
                    trainer.export_to_sac()
                    self._enqueue_actor_params()

            trainer.export_to_sac()
            self._drain_incoming()
            torch.save(
                {
                    "actor": self.sac_algo.policy.actor.state_dict(),
                    "critics": self.sac_algo.critic_ensemble.state_dict(),
                    "log_alpha": self.sac_algo.log_alpha.detach().cpu(),
                },
                out_dir / "hil_serl_checkpoint.pt",
            )
            return {
                "steps": step,
                "received_transitions": self.received_transitions,
                "received_interventions": self.received_interventions,
                "received_interactions": len(self.received_interactions),
                "param_pushes": self.param_pushes,
                "final_metrics": self.metrics_history[-1] if self.metrics_history else {},
                "checkpoint_path": str(out_dir / "hil_serl_checkpoint.pt"),
            }
        finally:
            if manage_device:
                ttml.close_device_mesh()
            if started_here:
                self.stop_grpc_server()


@dataclass
class HILSERLActorConfig:
    learner_host: str = "127.0.0.1"
    learner_port: int = 50051
    obs_dim: int = 8
    action_dim: int = 2
    hidden_dim: int = 64
    num_episodes: int = 10
    max_steps_per_episode: int = 32
    push_batch_size: int = 16
    intervention_prob: float = 0.0
    seed: int = 123


class TTHILSERLActor:
    """gRPC HIL-SERL Actor streaming transitions/interactions to ``TTHILSERLLearner`` and pulling weights."""

    def __init__(
        self,
        cfg: HILSERLActorConfig,
        *,
        env_factory: Optional[Callable[[], Any]] = None,
        intervention_fn: Optional[Callable[[np.ndarray, np.ndarray, int], Optional[np.ndarray]]] = None,
    ) -> None:
        self.cfg = cfg
        self.env_factory = env_factory
        self.intervention_fn = intervention_fn
        sac_mirror = build_default_sac_algorithm(
            cfg.obs_dim, cfg.action_dim, hidden_dim=cfg.hidden_dim
        )
        self.actor_policy = sac_mirror.policy
        self.actor_policy.eval()
        self._policy_lock = threading.Lock()
        self.param_updates_received: int = 0
        self.transitions_sent: int = 0
        self.interactions_sent: int = 0

    def _default_env(self):
        """Lightweight deterministic continuous-control env fallback when no Gym env is provided."""

        class _SyntheticReachEnv:
            def __init__(self, obs_dim: int, action_dim: int, seed: int) -> None:
                self.obs_dim = obs_dim
                self.action_dim = action_dim
                self.rng = np.random.default_rng(seed)
                self.state = np.zeros(obs_dim, dtype=np.float32)
                self.goal = np.zeros(action_dim, dtype=np.float32)
                self.t = 0

            def reset(self):
                self.t = 0
                self.state = self.rng.normal(0.0, 0.3, size=(self.obs_dim,)).astype(np.float32)
                self.goal = self.rng.uniform(-0.5, 0.5, size=(self.action_dim,)).astype(np.float32)
                return self.state.copy(), {}

            def step(self, action: np.ndarray):
                a = np.clip(np.asarray(action, dtype=np.float32).reshape(self.action_dim), -1.0, 1.0)
                self.state[: self.action_dim] = np.clip(self.state[: self.action_dim] + 0.1 * a, -2.0, 2.0)
                dist = float(np.linalg.norm(self.state[: self.action_dim] - self.goal))
                reward = -dist
                self.t += 1
                done = dist < 0.08
                return self.state.copy(), reward, done, False, {"dist": dist}

        return _SyntheticReachEnv(self.cfg.obs_dim, self.cfg.action_dim, self.cfg.seed)

    @torch.no_grad()
    def _select_action(self, obs_vec: np.ndarray) -> np.ndarray:
        from lerobot.utils.constants import OBS_STATE

        obs_t = torch.from_numpy(obs_vec.astype(np.float32)).unsqueeze(0)
        with self._policy_lock:
            act = self.actor_policy.select_action({OBS_STATE: obs_t})
        return act.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def run(self) -> Dict[str, Any]:
        """Connect to the gRPC learner, stream policy params, run episodes, and push transitions."""
        import grpc
        from lerobot.transport import services_pb2, services_pb2_grpc
        from lerobot.transport.utils import (
            MAX_MESSAGE_SIZE,
            bytes_to_state_dict,
            python_object_to_bytes,
            receive_bytes_in_chunks,
            send_bytes_in_chunks,
        )
        from lerobot.utils.constants import OBS_STATE

        rng = np.random.default_rng(self.cfg.seed)
        channel = grpc.insecure_channel(
            f"{self.cfg.learner_host}:{self.cfg.learner_port}",
            options=[
                ("grpc.max_receive_message_length", MAX_MESSAGE_SIZE),
                ("grpc.max_send_message_length", MAX_MESSAGE_SIZE),
            ],
        )
        stub = services_pb2_grpc.LearnerServiceStub(channel)

        # Wait for learner Ready handshake
        deadline = time.perf_counter() + 30.0
        while True:
            try:
                stub.Ready(services_pb2.Empty(), timeout=2.0)
                break
            except grpc.RpcError:
                if time.perf_counter() > deadline:
                    channel.close()
                    raise
                time.sleep(0.05)

        stop_evt = threading.Event()
        param_q: "queue.Queue[bytes]" = queue.Queue()

        def _recv_params():
            try:
                stream = stub.StreamParameters(services_pb2.Empty())
                receive_bytes_in_chunks(stream, param_q, stop_evt, log_prefix="[ACTOR] params")
            except grpc.RpcError:
                pass

        recv_thread = threading.Thread(target=_recv_params, daemon=True)
        recv_thread.start()

        def _apply_pending_params():
            latest = None
            while True:
                try:
                    latest = param_q.get_nowait()
                except queue.Empty:
                    break
            if latest is not None:
                sd = bytes_to_state_dict(latest)
                with self._policy_lock:
                    self.actor_policy.actor.load_state_dict(sd)
                self.param_updates_received += 1

        env = self.env_factory() if self.env_factory is not None else self._default_env()
        episode_rewards: List[float] = []
        pending_transitions: List[Dict[str, Any]] = []

        def _flush_transitions():
            if not pending_transitions:
                return
            buf = transitions_to_bytes(pending_transitions)
            stub.SendTransitions(
                send_bytes_in_chunks(buf, services_pb2.Transition, log_prefix="[ACTOR] transitions", silent=True)
            )
            self.transitions_sent += len(pending_transitions)
            pending_transitions.clear()

        try:
            for ep in range(self.cfg.num_episodes):
                _apply_pending_params()
                reset_out = env.reset()
                obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
                obs_v = np.asarray(obs, dtype=np.float32).reshape(self.cfg.obs_dim)
                ep_rew = 0.0
                ep_interventions = 0
                ep_steps = 0

                for step_i in range(self.cfg.max_steps_per_episode):
                    _apply_pending_params()
                    act = self._select_action(obs_v)
                    is_int = False
                    if self.intervention_fn is not None:
                        override = self.intervention_fn(obs_v, act, step_i)
                        if override is not None:
                            act = np.asarray(override, dtype=np.float32).reshape(self.cfg.action_dim)
                            is_int = True
                    elif self.cfg.intervention_prob > 0.0 and rng.random() < self.cfg.intervention_prob:
                        act = np.clip(-0.5 * obs_v[: self.cfg.action_dim], -1.0, 1.0).astype(np.float32)
                        is_int = True

                    if is_int:
                        ep_interventions += 1

                    step_out = env.step(act)
                    if len(step_out) == 5:
                        next_obs, rew, term, trunc, _ = step_out
                        done = bool(term or trunc)
                    else:
                        next_obs, rew, done, _ = step_out
                        trunc = False
                    next_v = np.asarray(next_obs, dtype=np.float32).reshape(self.cfg.obs_dim)
                    ep_rew += float(rew)
                    ep_steps += 1

                    pending_transitions.append(
                        {
                            "state": {OBS_STATE: torch.from_numpy(obs_v.copy())},
                            "action": torch.from_numpy(act.copy()),
                            "reward": float(rew),
                            "next_state": {OBS_STATE: torch.from_numpy(next_v.copy())},
                            "done": bool(done),
                            "truncated": bool(trunc),
                            "complementary_info": {"is_intervention": is_int},
                        }
                    )
                    if len(pending_transitions) >= self.cfg.push_batch_size:
                        _flush_transitions()
                    obs_v = next_v
                    if done:
                        break

                _flush_transitions()
                episode_rewards.append(ep_rew)
                msg = {
                    "episode": ep,
                    "episode_reward": ep_rew,
                    "episode_length": ep_steps,
                    "interventions": ep_interventions,
                }
                stub.SendInteractions(
                    send_bytes_in_chunks(
                        python_object_to_bytes(msg),
                        services_pb2.InteractionMessage,
                        log_prefix="[ACTOR] interactions",
                        silent=True,
                    )
                )
                self.interactions_sent += 1

            # Brief drain so final StreamParameters push from learner is observed
            time.sleep(0.15)
            _apply_pending_params()
            return {
                "episodes": self.cfg.num_episodes,
                "transitions_sent": self.transitions_sent,
                "interactions_sent": self.interactions_sent,
                "param_updates_received": self.param_updates_received,
                "mean_episode_reward": float(np.mean(episode_rewards)) if episode_rewards else 0.0,
            }
        finally:
            stop_evt.set()
            channel.close()
            recv_thread.join(timeout=2.0)


def learner_main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Tenstorrent Blackhole gRPC HIL-SERL Learner (ttml SAC)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=50051)
    ap.add_argument("--obs_dim", type=int, default=8)
    ap.add_argument("--action_dim", type=int, default=2)
    ap.add_argument("--hidden_dim", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--online_steps", type=int, default=50)
    ap.add_argument("--min_buffer_size", type=int, default=32)
    ap.add_argument("--push_freq", type=int, default=5)
    ap.add_argument("--output_dir", default="outputs/hil_serl_learner")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    cfg = HILSERLLearnerConfig(
        host=args.host,
        port=args.port,
        obs_dim=args.obs_dim,
        action_dim=args.action_dim,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        online_steps=args.online_steps,
        min_buffer_size=args.min_buffer_size,
        push_freq=args.push_freq,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    learner = TTHILSERLLearner(cfg)
    summary = learner.run()
    print(json.dumps(summary, indent=2))
    return 0


def actor_main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Tenstorrent Blackhole gRPC HIL-SERL Actor")
    ap.add_argument("--learner_host", default="127.0.0.1")
    ap.add_argument("--learner_port", type=int, default=50051)
    ap.add_argument("--obs_dim", type=int, default=8)
    ap.add_argument("--action_dim", type=int, default=2)
    ap.add_argument("--hidden_dim", type=int, default=64)
    ap.add_argument("--num_episodes", type=int, default=10)
    ap.add_argument("--max_steps_per_episode", type=int, default=32)
    ap.add_argument("--push_batch_size", type=int, default=16)
    ap.add_argument("--intervention_prob", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args(argv)

    cfg = HILSERLActorConfig(
        learner_host=args.learner_host,
        learner_port=args.learner_port,
        obs_dim=args.obs_dim,
        action_dim=args.action_dim,
        hidden_dim=args.hidden_dim,
        num_episodes=args.num_episodes,
        max_steps_per_episode=args.max_steps_per_episode,
        push_batch_size=args.push_batch_size,
        intervention_prob=args.intervention_prob,
        seed=args.seed,
    )
    actor = TTHILSERLActor(cfg)
    summary = actor.run()
    print(json.dumps(summary, indent=2))
    return 0
