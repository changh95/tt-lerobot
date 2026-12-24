"""Hugging Face Model Package Publisher matching ``changh95/pi05-base-p150`` style.

Builds a clean, self-contained package directory containing:
  - ``README.md`` (ASD-STE100 model card with YAML frontmatter, embedded LIBERO-Spatial
    ``<video controls>`` demo, compiled vs runtime parameter table, preset latency table,
    and Quickstart)
  - ``SERVING.md`` & ``PERF_PRESETS.md`` & ``tt-model.yaml`` (schema 5.1 weight pointer)
  - ``code/`` (modular persistent megakernel C++ kernels + Python API + FastAPI server)
  - ``demo/`` (``manifest.json``, combined ``.mp4``, poster ``.png``, per-task ``.mp4`` clips, ``README.md``)
  - ``media/`` (sample PNGs)
and pushes it directly to ``https://huggingface.co/changh95/<repo_name>``.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class HFPackageSpec:
    hf_repo: str  # e.g. "changh95/pi0-base-p150"
    model_name: str  # e.g. "pi0-base-p150"
    model_display: str  # e.g. "Pi-0"
    model_family_tag: str  # e.g. "vla" or "wam"
    base_weights_repo: str  # e.g. "lerobot/pi0_base"
    demo_weights_repo: str  # e.g. "lerobot/pi0_libero_finetuned_v044"
    license_name: str  # e.g. "apache-2.0" or "gemma"
    paper_arxiv: str  # e.g. "2410.24164"
    stages_summary: List[Tuple[str, str]]  # [(stage_name, description), ...]
    compiled_params: List[Tuple[str, str, str, str]]  # [(param, env, range, default), ...]
    runtime_params: List[Tuple[str, str, str, str]]  # [(param, field, range, default), ...]
    preset_latencies: List[Tuple[str, float, float, float]]  # [(preset_name, median_ms, p10_ms, p90_ms), ...]
    kernel_digest: str
    demo_manifest: Dict[str, Any]
    code_sources: List[Tuple[Path, str]]  # [(src_path, dest_rel_under_code), ...]
    demo_dir: Path
    extra_tags: Tuple[str, ...] = ()


def render_readme(spec: HFPackageSpec) -> str:
    dm = spec.demo_manifest
    video_url = f"https://huggingface.co/{spec.hf_repo}/resolve/main/demo/{dm['showcase_video']}" if dm.get("showcase_video") else ""
    poster_url = f"https://huggingface.co/{spec.hf_repo}/resolve/main/demo/{dm['poster_image']}" if dm.get("poster_image") else ""
    tags = [
        "blackhole",
        "p150",
        "p300c",
        "tenstorrent",
        "ttnn",
        "tt-metal",
        "megakernel",
        "robotics",
        spec.model_family_tag,
        *spec.extra_tags,
    ]
    tag_yaml = "\n".join(f"- {t}" for t in tags)
    stages_md = "\n".join(f"  - **{k}**: {v}" for k, v in spec.stages_summary)

    comp_rows = "\n".join(f"| `{a}` | `{b}` | {c} | `{d}` |" for a, b, c, d in spec.compiled_params)
    rt_rows = "\n".join(f"| `{a}` | `{b}` | {c} | `{d}` |" for a, b, c, d in spec.runtime_params)
    perf_rows = "\n".join(
        f"| `{name}` | **{med:.2f} ms** | {p10:.2f} ms | {p90:.2f} ms |"
        for name, med, p10, p90 in spec.preset_latencies
    )

    video_block = (
        f'<video controls width="520" src="{video_url}" poster="{poster_url}"></video>\n'
        if video_url
        else ""
    )

    e2e_note = (
        f"; true E2E median **{dm['e2e_ms_median']:.2f} ms**"
        + (f" (`p10 {dm['e2e_ms_p10']:.2f} ms`, `p90 {dm['e2e_ms_p90']:.2f} ms`)" if dm.get("e2e_ms_p10") is not None and dm.get("e2e_ms_p90") is not None else "")
        if dm.get("e2e_ms_median") is not None
        else ""
    )

    return f"""---
tags:
{tag_yaml}
license: {spec.license_name}
base_model:
- {spec.base_weights_repo}
pipeline_tag: robotics
---

# {spec.model_name}

Modular persistent Blackhole megakernel package for [{spec.model_display}](https://huggingface.co/{spec.base_weights_repo}) on Tenstorrent Blackhole (`p150` / QuietBox 2 `p300c`).

- Built with modular persistent `ttnn.generic_op` device programs replayed from Metal traces:
{stages_md}
- Kernel source digest: `{spec.kernel_digest}`
- Weights pointer: [{spec.base_weights_repo}](https://huggingface.co/{spec.base_weights_repo}) (weights are downloaded from HF Hub at runtime and never baked into this repo).
- Paper: [arXiv:{spec.paper_arxiv}](https://arxiv.org/abs/{spec.paper_arxiv}) · Port: [changh95/tt-lerobot](https://github.com/changh95/tt-lerobot)

---

## LIBERO-Spatial Closed-Loop Demo

{video_block}
- **Simulator**: MuJoCo `libero_spatial` (`MUJOCO_GL=egl`), closed-loop evaluation on 1 Blackhole chip (`11 × 10` scalable worker grid).
- **Demo weights**: [{spec.demo_weights_repo}](https://huggingface.co/{spec.demo_weights_repo})
- **Success rate**: **{dm['n_success']} / {dm['n_episodes']} ({dm['success_rate_pct']:.1f}%)**, 95% Wilson CI `[{dm['wilson_ci95_pct'][0]:.1f}%, {dm['wilson_ci95_pct'][1]:.1f}%]`.
- **Policy latency**: median **{dm['infer_ms_median']:.2f} ms** (`p10 {dm['infer_ms_p10']:.2f} ms`, `p90 {dm['infer_ms_p90']:.2f} ms`, `{dm['policy_calls_total']}` live closed-loop calls{e2e_note}).
- Full per-episode metrics and clips: [`demo/manifest.json`](demo/manifest.json) and [`demo/README.md`](demo/README.md).

---

## Compiled vs Runtime Parameters

### Compiled Parameters (fixed at trace / binary build)

| Parameter | Env / Config | Range | Default |
| :--- | :--- | :--- | :--- |
{comp_rows}

### Runtime Parameters (vary at boot or per request without recompiling)

| Parameter | API / Runtime Field | Range | Default |
| :--- | :--- | :--- | :--- |
{rt_rows}

---

## Preset Latency (1 Blackhole Chip, `11 × 10` Scalable Grid)

| Preset | Median Replay | p10 | p90 |
| :--- | :---: | :---: | :---: |
{perf_rows}

---

## Quickstart

```bash
# Install tt-lerobot on your Blackhole host
git clone https://github.com/changh95/tt-lerobot.git
cd tt-lerobot
source scripts/tt_env.sh 1chip 0

# Start FastAPI server (downloads weights from HF Hub into local cache):
python code/server/app.py --weights {spec.demo_weights_repo} --port 20000

# Send a prediction request:
curl -s http://127.0.0.1:20000/health
curl -s http://127.0.0.1:20000/info
```

See [`SERVING.md`](SERVING.md) for the HTTP `/predict` contract and [`PERF_PRESETS.md`](PERF_PRESETS.md) for preset details.
"""


def render_demo_readme(spec: HFPackageSpec) -> str:
    dm = spec.demo_manifest
    video_url = f"https://huggingface.co/{spec.hf_repo}/resolve/main/demo/{dm['showcase_video']}" if dm.get("showcase_video") else ""
    poster_url = f"https://huggingface.co/{spec.hf_repo}/resolve/main/demo/{dm['poster_image']}" if dm.get("poster_image") else ""
    ep_rows = "\n".join(
        f"| T{e['task_id']} ep{e['episode_idx']} | {e['instruction']} | {'PASS' if e['success'] else 'FAIL'} | {e['steps']} | {e['median_ms']:.2f} ms |"
        for e in dm.get("episodes", [])
    )
    return f"""# LIBERO-Spatial Closed-Loop Demo: {spec.model_display} on Blackhole

<video controls width="520" src="{video_url}" poster="{poster_url}"></video>

- **Weights**: `{spec.demo_weights_repo}`
- **Backend**: `{dm['backend']}`
- **Result**: **{dm['n_success']} / {dm['n_episodes']} ({dm['success_rate_pct']:.1f}%)**, median policy latency **{dm['infer_ms_median']:.2f} ms** (`p10 {dm['infer_ms_p10']:.2f} ms`, `p90 {dm['infer_ms_p90']:.2f} ms`).

| Trial | Instruction | Outcome | Steps | Median Latency |
| :--- | :--- | :---: | :---: | :---: |
{ep_rows}
"""


def build_and_upload_hf_package(
    spec: HFPackageSpec,
    stage_dir: str | Path,
    *,
    push: bool = True,
) -> Path:
    """Assemble the complete package under ``stage_dir`` and optionally push to Hugging Face."""
    root = Path(stage_dir)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    # 1. Docs & manifest
    (root / "README.md").write_text(render_readme(spec))
    (root / "PERF_PRESETS.md").write_text(
        f"# {spec.model_name} Preset Replay Latency\n\n"
        f"- Kernel digest: `{spec.kernel_digest}`\n"
        f"- Device: Tenstorrent Blackhole (`11 × 10` scalable worker grid)\n\n"
        "| Preset | Median (ms) | p10 (ms) | p90 (ms) |\n| :--- | :---: | :---: | :---: |\n"
        + "\n".join(f"| `{n}` | {m:.2f} | {p10:.2f} | {p90:.2f} |" for n, m, p10, p90 in spec.preset_latencies)
        + "\n"
    )
    (root / "SERVING.md").write_text(
        f"# Serving `{spec.model_name}` on Tenstorrent Blackhole\n\n"
        "Endpoints:\n"
        "- `GET /health` — returns `{\"status\": \"ok\"}`\n"
        "- `GET /info` — returns compiled preset geometry, runtime settings, and kernel digest\n"
        "- `POST /predict` — accepts `{images: [base64...], prompt: str, state: [float...], seed: int}` "
        "and returns `{actions: [[float...]], timing_ms: {inference: float}, prompt_bucket: int}`\n"
    )
    (root / "tt-model.yaml").write_text(
        f'schema: "5.1"\n'
        f"repo: {spec.hf_repo}\n"
        f"name: {spec.model_name}\n"
        f"kind: tt-dit-server\n"
        f"arch: blackhole\n"
        f"weights:\n"
        f"  repo: {spec.base_weights_repo}\n"
        f"  demo_repo: {spec.demo_weights_repo}\n"
        f"kernel_digest: {spec.kernel_digest}\n"
    )

    # 2. Copy code/
    code_dir = root / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    for src, rel in spec.code_sources:
        dst = code_dir / rel
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # 3. Copy demo/ + write demo/README.md
    demo_dst = root / "demo"
    shutil.copytree(spec.demo_dir, demo_dst)
    (demo_dst / "README.md").write_text(render_demo_readme(spec))

    if push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=spec.hf_repo, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(root),
            repo_id=spec.hf_repo,
            repo_type="model",
            commit_message=f"Publish {spec.model_name} modular persistent Blackhole megakernel + LIBERO-Spatial demo ({spec.demo_manifest['n_success']}/{spec.demo_manifest['n_episodes']}, {spec.demo_manifest['infer_ms_median']} ms)",
        )
        print(f"[hf_package] Published https://huggingface.co/{spec.hf_repo}", flush=True)
    return root
