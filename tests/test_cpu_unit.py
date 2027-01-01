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
    from tt_lerobot.megakernel import MEGAKERNEL_CATALOG
    from tt_lerobot.serve.megakernel_adapter import (
        MEGAKERNEL_ONLY_POLICIES,
        SUPPORTED_MEGAKERNEL_POLICIES,
        TTML_RTC_POLICIES,
        is_megakernel_available,
    )
    from tt_lerobot.train.unified_train import SUPPORTED_TT_POLICIES

    assert len(MEGAKERNEL_CATALOG) == 22
    assert len(SUPPORTED_MEGAKERNEL_POLICIES) == 23
    assert SUPPORTED_MEGAKERNEL_POLICIES == frozenset({"pi05", *MEGAKERNEL_CATALOG.keys()})
    expected_tt_policies = {
        "act",
        "diffusion",
        "vqbet",
        "multi_task_dit",
        "tdmpc",
        "smolvla",
        "pi0",
        "pi05",
        "pi0_fast",
        "fineart_vla",
        "xvla",
        "vla_jepa",
        "g05",
        "groot",
        "dm05",
        "evo1",
        "molmoact2",
        "eo1",
        "nat_vla",
        "wall_oss_05",
        "lingbot_vla_v2",
        "lawam",
        "cosmos3_nano",
        "cosmos3_edge",
        "fastwam",
        "longwam",
        "lingbot_va",
    }
    assert set(SUPPORTED_TT_POLICIES) == expected_tt_policies
    assert len(SUPPORTED_TT_POLICIES) == 27

    # auto picks megakernel for all 22 in-tree megakernels (chunk-only) + pi05 when available
    for pt in MEGAKERNEL_CATALOG:
        assert is_megakernel_available(pt) is True
        assert resolve_effective_engine(pt, "auto") == "megakernel"
        assert resolve_effective_engine(pt, "megakernel") == "megakernel"
    assert resolve_effective_engine("pi05", "auto", rtc_trained=False, backend_spec="dummy:Class") == "megakernel"

    # Non-megakernel policies stay on ttml under auto, and fail fast under explicit megakernel
    for non_mk in ("act", "diffusion", "vqbet", "multi_task_dit", "tdmpc"):
        assert is_megakernel_available(non_mk) is False
        assert resolve_effective_engine(non_mk, "auto") == "ttml"
        with pytest.raises(ValueError, match="engine='megakernel' supports"):
            resolve_effective_engine(non_mk, "megakernel")

    # RTC routes auto -> ttml for all 3 ttml-RTC policies (pi05, pi0, smolvla)
    for rtc_pt in TTML_RTC_POLICIES:
        assert resolve_effective_engine(rtc_pt, "auto", rtc_trained=True) == "ttml"
        assert resolve_effective_engine(rtc_pt, "auto", rtc_enabled=True) == "ttml"

    # Megakernel-only policies reject RTC cleanly under auto too
    for mk_only in sorted(MEGAKERNEL_ONLY_POLICIES):
        with pytest.raises(ValueError, match="RTC is not supported"):
            resolve_effective_engine(mk_only, "auto", rtc_enabled=True)

    # Explicit megakernel + rtc_trained/rtc_enabled without fallback or custom backend fails fast with actionable message
    with pytest.raises(ValueError, match="TT_LEROBOT_ENGINE='ttml'"):
        resolve_effective_engine("pi05", "megakernel", rtc_trained=True)
    with pytest.raises(ValueError, match="TT_LEROBOT_ENGINE='ttml'"):
        resolve_effective_engine("smolvla", "megakernel", rtc_enabled=True)

    # Explicit megakernel + rtc_trained WITH fallback succeeds
    assert resolve_effective_engine("pi05", "megakernel", rtc_trained=True, has_fallback=True) == "megakernel"
    assert resolve_effective_engine("smolvla", "megakernel", rtc_enabled=True, has_fallback=True) == "megakernel"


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
    from tt_lerobot.megakernel.common import kernel_source_digest
    from tt_lerobot.megakernel.registry import MEGAKERNEL_CATALOG, MULTICHIP_TP_CATALOG

    mk_root = Path(__file__).resolve().parents[1] / "tt_lerobot" / "megakernel"
    expected_single_chip = {
        "pi0",
        "smolvla",
        "pi0_fast",
        "lawam",
        "evo1",
        "dm05",
        "g05",
        "molmoact2",
        "lingbot_va",
        "cosmos3_edge",
        "fastwam",
        "longwam",
        "cosmos3_nano",
        "xvla",
        "vla_jepa",
        "groot",
        "rdt2",
        "fineart_vla",
        "nat_vla",
        "eo1",
        "wall_oss_05",
        "lingbot_vla_v2",
    }
    assert len(MEGAKERNEL_CATALOG) == 22
    assert set(MEGAKERNEL_CATALOG.keys()) == expected_single_chip

    for name, entry in MEGAKERNEL_CATALOG.items():
        pkg_dir = mk_root / entry.package_subdir
        assert pkg_dir.is_dir(), f"Missing megakernel package dir for {name}: {pkg_dir}"
        cpp_files = list(pkg_dir.rglob("*.cpp"))
        hpp_files = list(pkg_dir.rglob("*.hpp"))
        assert len(cpp_files) >= 3, f"Expected persistent RISC-V C++ kernels under {pkg_dir}, found {len(cpp_files)}"
        assert len(hpp_files) >= 1, f"Expected persistent RISC-V C++ headers under {pkg_dir}, found {len(hpp_files)}"
        live_digest = kernel_source_digest(sorted(p for p in pkg_dir.rglob("*") if p.suffix in (".cpp", ".hpp")))
        assert entry.kernel_digest == live_digest, (
            f"Stale kernel_digest for {name}: catalog={entry.kernel_digest} vs live={live_digest}"
        )
        assert entry.hf_repo.startswith("changh95/")
        assert len(entry.stages) >= 2
        assert entry.median_ms > 0.0

    # Verify Multi-Chip Fabric TP WAM catalog (fabric_tp + 3 TP WAMs)
    assert set(MULTICHIP_TP_CATALOG.keys()) == {"fabric_tp", "cosmos3_nano_tp", "lingbot_va_tp", "longwam_tp"}
    for tp_name, tp_entry in MULTICHIP_TP_CATALOG.items():
        pkg_dir = mk_root / tp_entry.package_subdir
        assert pkg_dir.is_dir(), f"Missing multi-chip TP package dir for {tp_name}: {pkg_dir}"
        src_files = [p for p in pkg_dir.rglob("*") if p.suffix in (".cpp", ".hpp")]
        assert len(src_files) >= 3, f"Expected C++/HPP kernel sources under {pkg_dir}, found {len(src_files)}"
        assert len(tp_entry.kernel_digest) == 16
        assert len(tp_entry.stages) >= 1


def test_universal_megakernel_specs_and_batch_extractors():
    import ast
    from tt_lerobot.megakernel import MEGAKERNEL_CATALOG
    from tt_lerobot.serve.megakernel_adapter import (
        MEGAKERNEL_POLICY_SPECS,
        _flat_state_to_groot_droid_state,
        extract_batch_images_u8,
        extract_batch_instruction,
        extract_batch_state,
    )

    expected_predict_methods = {
        "pi0_fast": "predict_libero_chunk_with_info",
        "lawam": "predict_chunk",
        "lingbot_va": "predict_chunk",
        "fastwam": "predict_chunk",
        "fineart_vla": "predict_actions",
    }

    repo_root = Path(__file__).resolve().parents[1]
    assert set(MEGAKERNEL_POLICY_SPECS.keys()) == set(MEGAKERNEL_CATALOG.keys())
    assert len(MEGAKERNEL_POLICY_SPECS) == 22
    for pt, spec in MEGAKERNEL_POLICY_SPECS.items():
        assert spec.policy_type == pt
        mod_file = repo_root / Path(*spec.module_path.split(".")).with_suffix(".py")
        assert mod_file.is_file(), f"Missing module file for {pt}: {mod_file}"
        tree = ast.parse(mod_file.read_text())
        cls_nodes = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
        assert spec.class_name in cls_nodes, f"{spec.class_name} not defined in {mod_file}"
        method_names = {
            n.name for n in cls_nodes[spec.class_name].body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        if spec.loader_kind == "from_pretrained":
            assert "from_pretrained" in method_names, f"{spec.class_name} missing from_pretrained in {mod_file}"
        expected_method = expected_predict_methods.get(pt, "predict")
        assert expected_method in method_names, f"{spec.class_name} missing {expected_method}() in {mod_file}"

    # Verify float [0, 1] BCHW, float [-1, 1] CHW, and uint8 HWC conversions & 2-cam / 3-cam alias ordering
    img0_f01 = torch.full((1, 3, 64, 64), 0.5, dtype=torch.float32)
    img1_u8 = np.full((64, 64, 3), 200, dtype=np.uint8)
    img2_u8 = np.full((64, 64, 3), 42, dtype=np.uint8)
    for cam0_k, cam1_k in (
        ("observation.images.image", "observation.images.image2"),
        ("observation.images.camera1", "observation.images.camera2"),
        ("observation.images.image", "observation.images.wrist_image"),
        ("observation.images.front", "observation.images.wrist"),
        ("observation.images.exterior_image_1_left", "observation.images.wrist_image_left"),
        ("observation.images.left_stereo", "observation.images.right_stereo"),
        ("observation.images.face_view", "observation.images.right_wrist_view"),
    ):
        imgs = extract_batch_images_u8({cam0_k: img0_f01, cam1_k: img1_u8}, num_cameras=2)
        assert len(imgs) == 2
        assert imgs[0].shape == (64, 64, 3) and imgs[0].dtype == np.uint8 and int(imgs[0][0, 0, 0]) in (127, 128)
        assert imgs[1].shape == (64, 64, 3) and imgs[1].dtype == np.uint8 and int(imgs[1][0, 0, 0]) == 200

    imgs3 = extract_batch_images_u8(
        {
            "observation.images.cam_high": img0_f01,
            "observation.images.cam_left_wrist": img1_u8,
            "observation.images.cam_right_wrist": img2_u8,
        },
        num_cameras=3,
    )
    assert len(imgs3) == 3
    assert int(imgs3[0][0, 0, 0]) in (127, 128)
    assert int(imgs3[1][0, 0, 0]) == 200
    assert int(imgs3[2][0, 0, 0]) == 42

    droid_st = _flat_state_to_groot_droid_state(np.zeros((8,), dtype=np.float32))
    assert droid_st["eef_9d"].shape == (9,)
    assert droid_st["gripper_position"].shape == (1,)
    assert droid_st["joint_position"].shape == (7,)
    assert np.allclose(droid_st["eef_9d"][3:9], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])

    st = extract_batch_state({"observation.state": torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)})
    assert st.shape == (3,) and st.dtype == np.float32 and np.allclose(st, [1.0, 2.0, 3.0])
    assert extract_batch_instruction({"task": ["pick up the bowl"]}) == "pick up the bowl"
    assert extract_batch_instruction({"instruction": "open the drawer"}) == "open the drawer"


def test_eval_cli_tt_flags_and_cluster_megakernel_env(tmp_path: Path):
    from tt_lerobot.eval.eval_cli import _extract_tt_cli_flags, _is_legacy_eval_cli

    argv = [
        "--policy.path=lerobot/smolvla_libero",
        "--env.type=libero",
        "--env.task=libero_spatial",
        "--engine=megakernel",
        "--no_tt_vision",
    ]
    assert _is_legacy_eval_cli(argv) is False
    cleaned, opts = _extract_tt_cli_flags(argv)
    assert cleaned == ["--policy.path=lerobot/smolvla_libero", "--env.type=libero", "--env.task=libero_spatial"]
    assert opts["engine"] == "megakernel" and opts["use_tt_vision"] is False

    # ClusterWorkerSpec validates engine and sets tensix dispatch + isolated cache for megakernel workers
    mk_worker = ClusterWorkerSpec(
        name="arm-mk", chip=1, kind="policy_server", port=7450, config_path="x.yaml", engine="megakernel"
    )
    orch = TTClusterOrchestrator([mk_worker], log_dir=tmp_path)
    prefix = orch._build_env_prefix(mk_worker)
    assert "TT_MK_DISPATCH" in prefix and "tt_metal_cache_chip1" in prefix

    bad_worker = ClusterWorkerSpec(
        name="arm-bad", chip=1, kind="policy_server", port=7451, config_path="x.yaml", engine="bogus"
    )
    with pytest.raises(ValueError, match="Unsupported engine"):
        TTClusterOrchestrator([bad_worker], log_dir=tmp_path)


def test_strict_zero_umd_import_invariant():
    """Verify importing serving, all 22 megakernels, Fabric TP packages, eval, rollout, train, and info CLIs NEVER imports ttnn or ttml."""
    import subprocess
    import sys

    code = """
import importlib
import sys
import tt_lerobot.serve
import tt_lerobot.serve.megakernel_adapter
import tt_lerobot.serve.tt_pi05_adapter
import tt_lerobot.serve.policy_server
import tt_lerobot.serve.cluster
import tt_lerobot.megakernel
import tt_lerobot.megakernel.registry
import tt_lerobot.eval.eval_cli
import tt_lerobot.scripts.rollout_cli
import tt_lerobot.scripts.info_cli
import tt_lerobot.train.unified_train

from tt_lerobot.megakernel.registry import MEGAKERNEL_CATALOG, MULTICHIP_TP_CATALOG
from tt_lerobot.serve import (
    SUPPORTED_MEGAKERNEL_POLICIES,
    is_megakernel_available,
    resolve_effective_engine,
)
from tt_lerobot.train.unified_train import SUPPORTED_TT_POLICIES

assert len(MEGAKERNEL_CATALOG) == 22
assert len(SUPPORTED_MEGAKERNEL_POLICIES) == 23
assert len(MULTICHIP_TP_CATALOG) == 4
assert "tdmpc" in SUPPORTED_TT_POLICIES

# Import EVERY single-chip megakernel package (22) and EVERY multi-chip Fabric TP package (4)
for entry in MEGAKERNEL_CATALOG.values():
    importlib.import_module(f"tt_lerobot.megakernel.{entry.package_subdir}")
    assert is_megakernel_available(entry.policy_type) is True
    assert resolve_effective_engine(entry.policy_type, "auto") == "megakernel"

for tp_entry in MULTICHIP_TP_CATALOG.values():
    importlib.import_module(f"tt_lerobot.megakernel.{tp_entry.package_subdir}")

assert resolve_effective_engine("tdmpc", "auto") == "ttml"
assert "ttnn" not in sys.modules, "ZERO-UMD VIOLATION: ttnn was imported!"
assert "ttml" not in sys.modules, "ZERO-UMD VIOLATION: ttml was imported!"
print("ZERO_UMD_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"Zero-UMD subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_UMD_OK" in proc.stdout


def test_all_27_ttml_policies_registered_lora_specs_and_delta_timestamps():
    import lerobot.policies  # noqa: F401
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.utils.constants import ACTION
    from tt_lerobot.models.model_utils import _DEFAULT_LORA_SPECS
    from tt_lerobot.train.unified_train import SUPPORTED_TT_POLICIES, _compute_delta_timestamps

    known = set(PreTrainedConfig.get_known_choices().keys())
    assert len(SUPPORTED_TT_POLICIES) == 27
    for pt in SUPPORTED_TT_POLICIES:
        assert pt in known, f"{pt} is not a registered LeRobot policy type"

    # Every policy either has a custom inject_vlm_lora method or an entry in _DEFAULT_LORA_SPECS
    custom_lora = {"smolvla", "pi0", "pi05", "fineart_vla", "tdmpc"}
    for pt in SUPPORTED_TT_POLICIES:
        if pt not in custom_lora:
            assert pt in _DEFAULT_LORA_SPECS, f"Missing _DEFAULT_LORA_SPECS entry for {pt}"

    # Verify _compute_delta_timestamps returns action timestamps for all 27 policies
    fake_meta = SimpleNamespace(fps=30.0, features={ACTION: {}, "observation.state": {}})
    for pt in SUPPORTED_TT_POLICIES:
        fake_cfg = SimpleNamespace(
            type=pt,
            chunk_size=16,
            action_horizon=16,
            horizon=16,
            n_obs_steps=2,
            n_action_pred_token=3,
            action_chunk_size=4,
            input_features={"observation.state": {}},
        )
        dt = _compute_delta_timestamps(fake_cfg, fake_meta, {})
        assert ACTION in dt and len(dt[ACTION]) > 0, f"Missing action delta_timestamps for {pt}"







