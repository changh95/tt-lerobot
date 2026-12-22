"""Zero-UMD catalog of all 13 modular persistent Blackhole ``ttnn.generic_op`` megakernels in ``tt_lerobot``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class MegakernelCatalogEntry:
    policy_type: str
    family: str  # "vla" | "wam"
    hf_repo: str
    demo_weights: str
    suite: str
    success_str: str
    median_ms: float
    kernel_digest: str
    stages: Tuple[str, ...]
    package_subdir: str


MEGAKERNEL_CATALOG: Dict[str, MegakernelCatalogEntry] = {
    "pi0": MegakernelCatalogEntry(
        policy_type="pi0",
        family="vla",
        hf_repo="changh95/pi0-base-p150",
        demo_weights="lerobot/pi0_libero_finetuned_v044",
        suite="libero_spatial",
        success_str="16/20 (80.0%)",
        median_ms=55.41,
        kernel_digest="7111a7ce24a0e4ff",
        stages=("VISION", "PREFIX", "PI0_EXPERT"),
        package_subdir="pi0",
    ),
    "smolvla": MegakernelCatalogEntry(
        policy_type="smolvla",
        family="vla",
        hf_repo="changh95/smolvla-base-p150",
        demo_weights="lerobot/smolvla_libero",
        suite="libero_spatial",
        success_str="17/20 (85.0%)",
        median_ms=28.70,
        kernel_digest="9676a983657a2a23",
        stages=("SMOL_VISION", "SMOL_PREFIX", "SMOL_EXPERT"),
        package_subdir="smolvla",
    ),
    "pi0_fast": MegakernelCatalogEntry(
        policy_type="pi0_fast",
        family="vla",
        hf_repo="changh95/pi0-fast-base-p150",
        demo_weights="lerobot/pi0fast-libero",
        suite="libero_spatial",
        success_str="19/20 (95.0%)",
        median_ms=309.75,
        kernel_digest="683782a3262073a2",
        stages=("VISION", "PREFIX", "FAST_DECODE"),
        package_subdir="pi0_fast",
    ),
    "lawam": MegakernelCatalogEntry(
        policy_type="lawam",
        family="wam",
        hf_repo="changh95/lawam-base-p150",
        demo_weights="jialei02/lawam-libero-sft-lerobot",
        suite="libero_spatial",
        success_str="19/20 (95.0%)",
        median_ms=34.76,
        kernel_digest="780385b36c013974",
        stages=("VisionMK", "PrefixMK", "DINOv3MK", "LAMDecoderMK", "DiTPrepMK", "DiTLoopMK"),
        package_subdir="lawam",
    ),
    "evo1": MegakernelCatalogEntry(
        policy_type="evo1",
        family="vla",
        hf_repo="changh95/evo1-base-p150",
        demo_weights="zuoxingdong/evo1_libero",
        suite="libero_spatial",
        success_str="20/20 (100.0%)",
        median_ms=100.21,
        kernel_digest="d756862a5452c604",
        stages=("EVO_VISION", "EVO_PREFIX", "EVO_EXPERT"),
        package_subdir="evo1",
    ),
    "dm05": MegakernelCatalogEntry(
        policy_type="dm05",
        family="vla",
        hf_repo="changh95/dm05-base-p150",
        demo_weights="lerobot/dm05_libero",
        suite="libero_spatial",
        success_str="20/20 (100.0%)",
        median_ms=159.29,
        kernel_digest="50e168460c7325cc",
        stages=("DM05_VISION", "DM05_PREFIX", "DM05_EXPERT"),
        package_subdir="dm05",
    ),
    "g05": MegakernelCatalogEntry(
        policy_type="g05",
        family="vla",
        hf_repo="changh95/g05-base-p150",
        demo_weights="lerobot/g05_libero",
        suite="libero_spatial",
        success_str="20/20 (100.0%)",
        median_ms=56.24,
        kernel_digest="16192e0981edae26",
        stages=("G05_VISION", "G05_PREFIX", "G05_EXPERT"),
        package_subdir="g05",
    ),
    "molmoact2": MegakernelCatalogEntry(
        policy_type="molmoact2",
        family="vla",
        hf_repo="changh95/molmoact2-base-p150",
        demo_weights="allenai/MolmoAct2-LIBERO-LeRobot",
        suite="libero_spatial",
        success_str="20/20 (100.0%)",
        median_ms=123.10,
        kernel_digest="3c77fdc0d96bcedc",
        stages=("MOLMO_VISION", "MOLMO_PREFIX", "MOLMO_EXPERT"),
        package_subdir="molmoact2",
    ),
    "lingbot_va": MegakernelCatalogEntry(
        policy_type="lingbot_va",
        family="wam",
        hf_repo="changh95/lingbot-va-base-p150",
        demo_weights="lerobot/lingbot_va_libero_long",
        suite="libero_10",
        success_str="20/20 (100.0%)",
        median_ms=565.29,
        kernel_digest="b42d6ad7695f45c4",
        stages=("LVA_VIDEO_LOOP", "LVA_ACTION_LOOP", "LVA_VIDEO_COMMIT", "LVA_ACTION_COMMIT"),
        package_subdir="lingbot_va",
    ),
    "cosmos3_edge": MegakernelCatalogEntry(
        policy_type="cosmos3_edge",
        family="wam",
        hf_repo="changh95/cosmos3-edge-base-p150",
        demo_weights="lerobot/Cosmos3-Edge-Policy-LIBERO",
        suite="libero_spatial",
        success_str="19/20 (95.0%)",
        median_ms=362.39,
        kernel_digest="110da54c1faeb67e",
        stages=("C3E_PREFIX", "C3E_GEN_DENOISE"),
        package_subdir="cosmos3_edge",
    ),
    "fastwam": MegakernelCatalogEntry(
        policy_type="fastwam",
        family="wam",
        hf_repo="changh95/fastwam-base-p150",
        demo_weights="lerobot/fastwam_libero_uncond_2cam224",
        suite="libero_spatial",
        success_str="17/20 (85.0%)",
        median_ms=158.93,
        kernel_digest="54dde063eb191088",
        stages=("VAE_ENC", "VIDEO_PREFILL", "ACTION_LOOP"),
        package_subdir="fastwam",
    ),
    "longwam": MegakernelCatalogEntry(
        policy_type="longwam",
        family="wam",
        hf_repo="changh95/longwam-base-p150",
        demo_weights="Efficient-Large-Model/Long-WAM-LIBERO-IDM-LeRobot",
        suite="libero_spatial",
        success_str="18/20 (90.0%)",
        median_ms=937.74,
        kernel_digest="eaa14cc9a338e765",
        stages=("LW_VAE_ENC", "LW_CLEAN_PREFILL", "LW_VIDEO_IMAGINE", "LW_ACTION_LOOP"),
        package_subdir="longwam",
    ),
    "cosmos3_nano": MegakernelCatalogEntry(
        policy_type="cosmos3_nano",
        family="wam",
        hf_repo="changh95/cosmos3-nano-base-p150",
        demo_weights="lerobot/Cosmos3-Nano-Policy-LIBERO",
        suite="libero_spatial",
        success_str="19/20 (95.0%)",
        median_ms=1271.57,
        kernel_digest="b444b8cf232ac8d5",
        stages=("C3N_PREFIX", "C3N_GEN_DENOISE"),
        package_subdir="cosmos3_nano",
    ),
}
