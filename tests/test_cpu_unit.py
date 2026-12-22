"""Pure-CPU unit tests (zero Blackhole hardware required).

Run in CI or on CPU-only hosts:
  pytest -m "not tt" -v
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tt_lerobot.serve.cluster import ClusterWorkerSpec, TTClusterOrchestrator, load_cluster_config
from tt_lerobot.serve.tt_pi05_adapter import TTPI05MegakernelAdapter, resolve_effective_engine
from tt_lerobot.train.train_utils import (
    MetricsLogger,
    TTParameterEMA,
    apply_sample_weights_to_loss_mask,
    split_train_eval_episodes,
)


def test_cluster_yaml_loads_and_validates_duplicate_chips(tmp_path: Path):
    cfg_path = Path(__file__).resolve().parents[1] / "examples" / "remote_inference" / "quietbox2_4chip_cluster.yaml"
    workers = load_cluster_config(cfg_path)
    assert len(workers) == 4
    assert {w.chip for w in workers} == {0, 1, 2, 3}

    # Duplicate chip assignment must be rejected immediately
    dup = [
        ClusterWorkerSpec(name="a", chip=0, kind="policy_server", port=7000, config_path="x.yaml"),
        ClusterWorkerSpec(name="b", chip=0, kind="vlm_server", port=8000),
    ]
    with pytest.raises(ValueError, match="Duplicate Blackhole chip"):
        TTClusterOrchestrator(dup, log_dir=tmp_path)


def test_metrics_logger_writes_valid_jsonl(tmp_path: Path):
    p = tmp_path / "sub" / "metrics.jsonl"
    ml = MetricsLogger(jsonl_path=p)
    ml.log(1, {"loss": 0.5, "lr": 1e-4})
    ml.log(2, {"loss": 0.4, "lr": 9e-5})
    ml.close()
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    assert len(rows) == 2
    assert rows[0]["step"] == 1 and rows[1]["loss"] == 0.4


def test_rabc_weighting_dp_invariance():
    rng = np.random.default_rng(0)
    mask = np.ones((8, 1, 16, 6), dtype=np.float32)
    mask[0, 0, -4:, :] = 0.0
    w = np.array([0.0, 0.5, 1.0, 1.5, 1.0, 0.0, 2.0, 2.0], dtype=np.float32)
    sq = rng.uniform(0.0, 2.0, size=mask.shape).astype(np.float32)
    expected = float((((sq * mask).sum((1, 2, 3)) / mask.sum((1, 2, 3))) * w).mean())
    for dp in (1, 2, 4):
        wm, vc = apply_sample_weights_to_loss_mask(mask, w, dp_size=dp)
        bs = 8 // dp
        got = float(np.mean([(sq[i * bs : (i + 1) * bs] * wm[i * bs : (i + 1) * bs]).sum() / vc for i in range(dp)]))
        assert abs(got - expected) < 1e-5


def test_megakernel_adapter_rtc_fallback_routing():
    """Verify TTPI05MegakernelAdapter routes chunk -> megakernel and rtc_trained -> fallback cleanly."""
    calls: list[str] = []

    class _FakeMK:
        supports_rtc_trained = False

        def sample_actions(self, images, img_masks, tokens, masks, noise=None, **kw):
            calls.append("megakernel")
            return torch.ones((1, 50, 32), dtype=torch.float32) * 2.0

    class _FakeFallback:
        def sample_actions(self, images, img_masks, tokens, masks, noise=None, **kw):
            calls.append("fallback_rtc")
            return torch.ones((1, 50, 32), dtype=torch.float32) * 5.0

    rtc_on = {"enabled": False}
    fake_policy = SimpleNamespace(
        config=SimpleNamespace(
            chunk_size=50,
            max_action_dim=32,
            num_inference_steps=10,
            rtc_training_max_delay=8,
            pretrained_path=None,
        ),
        model=SimpleNamespace(
            _rtc_enabled=lambda: rtc_on["enabled"],
            rtc_processor=SimpleNamespace(rtc_config=SimpleNamespace(mode="trained")),
            sample_noise=lambda shape, dev: torch.zeros(shape, device=dev),
        ),
    )

    adapter = TTPI05MegakernelAdapter(fake_policy, backend=_FakeMK(), fallback_engine=_FakeFallback())
    imgs = [torch.zeros(1, 3, 224, 224)]
    imasks = [torch.ones(1, dtype=torch.bool)]
    toks = torch.ones(1, 16, dtype=torch.long)
    tmask = torch.ones(1, 16, dtype=torch.bool)

    out_chunk = adapter.sample_actions(imgs, imasks, toks, tmask)
    assert calls == ["megakernel"] and float(out_chunk.mean()) == pytest.approx(2.0)

    rtc_on["enabled"] = True
    out_rtc = adapter.sample_actions(imgs, imasks, toks, tmask, inference_delay=2)
    assert calls == ["megakernel", "fallback_rtc"] and float(out_rtc.mean()) == pytest.approx(5.0)


def test_resolve_effective_engine_auto_and_rtc_failfast():
    # auto picks megakernel for pi05 chunk-only (when tt-pi-0.5 is present), ttml for rtc_trained / others
    assert resolve_effective_engine("smolvla", "auto") == "ttml"
    assert resolve_effective_engine("act", "auto") == "ttml"
    assert resolve_effective_engine("pi05", "auto", rtc_trained=True) == "ttml"
    assert resolve_effective_engine("pi05", "auto", rtc_trained=False, backend_spec="dummy:Class") == "megakernel"

    # Explicit megakernel + rtc_trained without fallback or custom backend fails fast with actionable message
    with pytest.raises(ValueError, match="TT_LEROBOT_ENGINE='ttml'"):
        resolve_effective_engine("pi05", "megakernel", rtc_trained=True)

    # Explicit megakernel for non-pi05 policy fails fast
    with pytest.raises(ValueError, match="only supports policy type 'pi05'"):
        resolve_effective_engine("smolvla", "megakernel")

    # Explicit megakernel + rtc_trained WITH fallback succeeds
    assert resolve_effective_engine("pi05", "megakernel", rtc_trained=True, has_fallback=True) == "megakernel"


def test_split_train_eval_episodes_and_ema_schedules():
    from lerobot.optim.ema import ConstantEMAConfig, PowerEMAConfig, WarmupEMAConfig

    tr, ev = split_train_eval_episodes(20, exclude_episodes=[0, 19], eval_split=0.2, seed=42)
    assert tr is not None and ev is not None
    assert 0 not in tr and 0 not in ev and 19 not in tr and 19 not in ev
    assert set(tr).isdisjoint(set(ev))
    assert len(tr) + len(ev) == 18

    ema_c = TTParameterEMA(ConstantEMAConfig(decay=0.99, update_after_step=5))
    assert ema_c.get_decay(4) == 0.0
    assert ema_c.get_decay(5) == pytest.approx(0.99)

    ema_w = TTParameterEMA(WarmupEMAConfig(inv_gamma=1.0, power=0.75, min_decay=0.0, max_decay=0.999))
    assert 0.0 < ema_w.get_decay(10) < 0.999

    ema_p = TTParameterEMA(PowerEMAConfig(sigma_rel=0.1))
    assert 0.0 <= ema_p.get_decay(10) <= 1.0


def test_cluster_2chip_tp_yaml_and_multi_chip_conflict(tmp_path: Path):
    cfg_path = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "remote_inference"
        / "quietbox2_2chip_tp_vlm_plus_sys1.yaml"
    )
    workers = load_cluster_config(cfg_path)
    assert len(workers) == 3
    assert [w.resolved_chips() for w in workers] == [(0,), (1,), (2, 3)]
    orch = TTClusterOrchestrator(workers, log_dir=tmp_path)
    assert "2chip 2,3" in orch._build_env_prefix(workers[2])

    conflict = [
        ClusterWorkerSpec(name="a", chip=2, kind="policy_server", port=7447, config_path="x.yaml"),
        ClusterWorkerSpec(name="vlm", chips=[2, 3], kind="vlm_server", port=8000),
    ]
    with pytest.raises(ValueError, match="Duplicate Blackhole chip"):
        TTClusterOrchestrator(conflict, log_dir=tmp_path)


def test_tt_lerobot_info_zero_umd_and_eval_cli_routing():
    from tt_lerobot.eval.eval_cli import _is_legacy_eval_cli
    from tt_lerobot.scripts.info_cli import get_tt_sys_info

    info = get_tt_sys_info()
    assert "LeRobot version" in info
    assert "tt-lerobot version" in info
    assert "Tenstorrent devices (/dev/tenstorrent/*)" in info
    assert "tt-lerobot-rollout" in info["tt-lerobot scripts"]

    assert _is_legacy_eval_cli(["--policy_path", "x", "--env_type", "pusht"]) is True
    assert _is_legacy_eval_cli(["--policy.path=x", "--env.type=pusht", "--eval.n_episodes=2"]) is False


def test_all_7_upstream_schedulers_and_6_optimizers_exact():
    from lerobot.optim.optimizers import (
        AdamConfig,
        AdamWConfig,
        MultiAdamConfig,
        PraxisAdamWConfig,
        SGDConfig,
        XVLAAdamWConfig,
    )
    from lerobot.optim.schedulers import (
        ConstantWithWarmupSchedulerConfig,
        CosineAnnealingWithWarmupSchedulerConfig,
        CosineDecayWithWarmupSchedulerConfig,
        DiffuserSchedulerConfig,
        FrozenWarmupConstantSchedulerConfig,
        VQBeTSchedulerConfig,
        WarmupStableDecaySchedulerConfig,
    )
    from tt_lerobot.train.optim_factory import TTUpstreamLRScheduler, compute_param_groups_spec

    schedulers = [
        CosineDecayWithWarmupSchedulerConfig(num_warmup_steps=2, num_decay_steps=10, peak_lr=1e-3, decay_lr=1e-4),
        CosineAnnealingWithWarmupSchedulerConfig(num_warmup_steps=3),
        ConstantWithWarmupSchedulerConfig(num_warmup_steps=3),
        WarmupStableDecaySchedulerConfig(num_warmup_steps=2, num_decay_steps=3, min_lr_ratio=0.1),
        DiffuserSchedulerConfig(name="cosine", num_warmup_steps=2),
        VQBeTSchedulerConfig(num_warmup_steps=2, num_vqvae_training_steps=3),
        FrozenWarmupConstantSchedulerConfig(num_warmup_steps=2, freeze_steps=2, warmup_steps_heads=2),
    ]
    for scfg in schedulers:
        init_lrs = [1e-3, 5e-4] if isinstance(scfg, FrozenWarmupConstantSchedulerConfig) else [1e-3]
        ref_opt = torch.optim.SGD([{"params": [torch.zeros(1)], "lr": lr} for lr in init_lrs])
        ref_sched = scfg.build(ref_opt, num_training_steps=10)
        tt_sched = TTUpstreamLRScheduler(scfg, init_lrs, num_training_steps=10)
        for _ in range(10):
            assert tt_sched.get_lrs() == pytest.approx(ref_sched.get_last_lr(), abs=1e-9)
            ref_sched.step()
            tt_sched.step()

    names = ["vlm_layers.0.q_proj", "soft_prompt.weight", "expert_layers.0.q_proj"]
    g_xvla = compute_param_groups_spec(XVLAAdamWConfig(lr=1e-3, weight_decay=1e-2, soft_prompt_lr_scale=0.5), names, 1e-3, 1e-2)
    assert len(g_xvla) == 3 and g_xvla[0]["lr"] == pytest.approx(1e-4) and g_xvla[1]["lr"] == pytest.approx(5e-4)
    g_multi = compute_param_groups_spec(MultiAdamConfig(lr=1e-3, optimizer_groups={"vlm": {"lr": 2e-4}}), names, 1e-3, 0.0)
    assert len(g_multi) == 2 and g_multi[0]["lr"] == pytest.approx(2e-4)
    for ocfg in (AdamConfig(), AdamWConfig(), PraxisAdamWConfig(), SGDConfig()):
        g = compute_param_groups_spec(ocfg, names, 1e-3, 1e-4)
        assert len(g) == 1 and len(g[0]["params"]) == 3


def test_megakernel_catalog_zero_umd_and_kernel_sources_present():
    from tt_lerobot.megakernel import MEGAKERNEL_CATALOG

    mk_root = Path(__file__).resolve().parents[1] / "tt_lerobot" / "megakernel"
    assert len(MEGAKERNEL_CATALOG) == 13
    for name, entry in MEGAKERNEL_CATALOG.items():
        pkg_dir = mk_root / entry.package_subdir
        assert pkg_dir.is_dir(), f"Missing megakernel package dir for {name}: {pkg_dir}"
        cpp_files = list(pkg_dir.rglob("*.cpp"))
        assert len(cpp_files) >= 3, f"Expected persistent RISC-V C++ kernels under {pkg_dir}, found {len(cpp_files)}"
        assert entry.hf_repo.startswith("changh95/")
        assert len(entry.stages) >= 2





