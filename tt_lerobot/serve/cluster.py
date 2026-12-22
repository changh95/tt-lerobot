"""Multi-chip QuietBox 2 Serving Orchestrator (``tt-lerobot-cluster``).

Launches and supervises up to 4 isolated Tenstorrent Blackhole chips simultaneously
(``TT_VISIBLE_DEVICES=<chip>`` + ``p150_mesh_graph_descriptor.textproto`` per process):
  - **4× Multi-Robot PolicyServers** (``arm-0..3`` on Chips 0, 1, 2, 3 over Zenoh)
  - **Hybrid System 1 + System 2 Cluster** (e.g. 3× Zenoh ``tt-lerobot-policy-server``
    on Chips 0–2 + 1× OpenAI ``tt-lerobot-vlm-server`` ``Qwen3-VL-4B-Instruct`` on Chip 3)

Example YAML (``examples/remote_inference/quietbox2_4chip_cluster.yaml``):
  workers:
    - name: arm-0
      chip: 0
      kind: policy_server
      config_path: examples/remote_inference/smolvla_pusht_server.yaml
      port: 7447
      engine: ttml
    - name: planner
      chip: 3
      kind: vlm_server
      host: 0.0.0.0
      port: 8000
      model_id: Qwen/Qwen3-VL-4B-Instruct

Usage:
  tt-lerobot-cluster --config examples/remote_inference/quietbox2_4chip_cluster.yaml
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
TT_ENV_SCRIPT = REPO_ROOT / "scripts" / "tt_env.sh"


@dataclass
class ClusterWorkerSpec:
    name: str
    chip: int
    kind: str  # "policy_server" | "vlm_server"
    port: int
    host: str = "127.0.0.1"
    # policy_server fields
    config_path: Optional[str] = None
    deployment: Optional[str] = None
    engine: str = "ttml"
    # vlm_server fields
    model_id: str = "Qwen/Qwen3-VL-4B-Instruct"
    max_seq_len: int = 4096
    extra_env: Dict[str, str] = field(default_factory=dict)


def _port_open(host: str, port: int) -> bool:
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    try:
        with socket.create_connection((probe_host, port), timeout=0.25):
            return True
    except OSError:
        return False


def _http_healthy(host: str, port: int) -> bool:
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    try:
        with urllib.request.urlopen(f"http://{probe_host}:{port}/health", timeout=1.0) as resp:
            return resp.status == 200
    except Exception:
        return False


class TTClusterOrchestrator:
    """Supervises isolated Blackhole serving workers across QuietBox 2 chips."""

    def __init__(
        self,
        workers: List[ClusterWorkerSpec],
        *,
        log_dir: Optional[str | Path] = None,
    ) -> None:
        chips_seen = set()
        for w in workers:
            if w.chip in chips_seen:
                raise ValueError(f"Duplicate Blackhole chip assignment: chip {w.chip} assigned more than once")
            if w.kind not in ("policy_server", "vlm_server"):
                raise ValueError(f"Unknown worker kind '{w.kind}' for worker '{w.name}'")
            chips_seen.add(w.chip)

        self.workers = workers
        self.log_dir = Path(log_dir) if log_dir else Path(tempfile.mkdtemp(prefix="tt_lerobot_cluster_"))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._procs: Dict[str, subprocess.Popen] = {}
        self._fhs: Dict[str, Any] = {}
        self._tmp_cfgs: List[Path] = []
        self._stopping = False

    def _prepare_policy_config(self, worker: ClusterWorkerSpec) -> Path:
        if not worker.config_path:
            raise ValueError(f"Worker '{worker.name}' (policy_server) requires config_path")
        src = Path(worker.config_path)
        if not src.is_absolute():
            src = REPO_ROOT / src
        raw = yaml.safe_load(src.read_text())
        if worker.deployment:
            raw["deployment"] = worker.deployment
        raw.setdefault("zenoh", {})
        raw["zenoh"]["listen_endpoints"] = [f"tcp/{worker.host}:{worker.port}"]
        out_cfg = self.log_dir / f"{worker.name}_chip{worker.chip}.yaml"
        out_cfg.write_text(yaml.safe_dump(raw, sort_keys=False))
        self._tmp_cfgs.append(out_cfg)
        return out_cfg

    def start(self) -> None:
        bin_dir = Path(sys.executable).parent
        for w in self.workers:
            log_path = self.log_dir / f"{w.name}_chip{w.chip}.log"
            fh = open(log_path, "w")
            self._fhs[w.name] = fh

            env_prefix = f"source {TT_ENV_SCRIPT} 1chip {w.chip} && PYTHONUNBUFFERED=1 "
            for k, v in w.extra_env.items():
                env_prefix += f"{k}={v} "

            if w.kind == "policy_server":
                cfg_file = self._prepare_policy_config(w)
                cmd = (
                    f"{env_prefix}TT_LEROBOT_ENGINE={w.engine} "
                    f"{bin_dir / 'tt-lerobot-policy-server'} --config_path={cfg_file}"
                )
            else:
                cmd = (
                    f"{env_prefix}{bin_dir / 'tt-lerobot-vlm-server'} "
                    f"--model {w.model_id} --host {w.host} --port {w.port} "
                    f"--max_seq_len {w.max_seq_len}"
                )

            print(f"[cluster] Launching '{w.name}' ({w.kind}) on Blackhole Chip {w.chip} -> {w.host}:{w.port} (log: {log_path})")
            proc = subprocess.Popen(
                ["bash", "-lc", cmd],
                cwd=str(REPO_ROOT),
                stdout=fh,
                stderr=subprocess.STDOUT,
            )
            self._procs[w.name] = proc

    def wait_ready(self, timeout_s: float = 240.0) -> Dict[str, float]:
        t0 = time.perf_counter()
        deadline = time.time() + timeout_s
        ready_times: Dict[str, float] = {}
        while time.time() < deadline:
            for w in self.workers:
                if w.name in ready_times:
                    continue
                proc = self._procs[w.name]
                if proc.poll() is not None:
                    self._fhs[w.name].flush()
                    log_txt = (self.log_dir / f"{w.name}_chip{w.chip}.log").read_text()[-2500:]
                    raise RuntimeError(f"Worker '{w.name}' (chip {w.chip}) exited early (rc={proc.returncode}):\n{log_txt}")
                is_up = (
                    _port_open(w.host, w.port)
                    if w.kind == "policy_server"
                    else _http_healthy(w.host, w.port)
                )
                if is_up:
                    ready_times[w.name] = time.perf_counter() - t0
                    print(f"[cluster] READY '{w.name}' (chip {w.chip}, {w.kind}) in {ready_times[w.name]:.1f}s")
            if len(ready_times) == len(self.workers):
                return ready_times
            time.sleep(0.5)
        missing = [w.name for w in self.workers if w.name not in ready_times]
        raise TimeoutError(f"Timed out waiting for cluster workers: {missing} (logs in {self.log_dir})")

    def stop(self) -> None:
        if self._stopping:
            return
        self._stopping = True
        for name, proc in self._procs.items():
            if proc.poll() is None:
                proc.terminate()
        for name, proc in self._procs.items():
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        for fh in self._fhs.values():
            try:
                fh.close()
            except Exception:
                pass
        self._procs.clear()
        self._fhs.clear()

    def serve_forever(self, startup_timeout_s: float = 240.0) -> None:
        self.start()
        prev_sigint = signal.signal(signal.SIGINT, lambda *_: self.stop())
        prev_sigterm = signal.signal(signal.SIGTERM, lambda *_: self.stop())
        try:
            self.wait_ready(timeout_s=startup_timeout_s)
            print(f"[cluster] All {len(self.workers)} Blackhole chips READY! Serving (Ctrl-C to stop)...")
            while not self._stopping:
                for w in self.workers:
                    proc = self._procs.get(w.name)
                    if proc is not None and proc.poll() is not None:
                        raise RuntimeError(f"Worker '{w.name}' (chip {w.chip}) terminated unexpectedly (rc={proc.returncode})")
                time.sleep(1.0)
        finally:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)
            self.stop()


def load_cluster_config(path: str | Path) -> List[ClusterWorkerSpec]:
    data = yaml.safe_load(Path(path).read_text())
    return [ClusterWorkerSpec(**entry) for entry in data.get("workers", [])]


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-chip QuietBox 2 Blackhole serving orchestrator")
    parser.add_argument("--config", required=True, help="YAML cluster manifest (see examples/remote_inference/quietbox2_4chip_cluster.yaml)")
    parser.add_argument("--log_dir", default="outputs/cluster_logs")
    parser.add_argument("--startup_timeout_s", type=float, default=240.0)
    args = parser.parse_args()

    workers = load_cluster_config(args.config)
    orch = TTClusterOrchestrator(workers, log_dir=args.log_dir)
    orch.serve_forever(startup_timeout_s=args.startup_timeout_s)


if __name__ == "__main__":
    main()
