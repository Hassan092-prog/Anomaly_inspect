"""Anomalib WinCLIP runner (``T-012``): zero-shot and few-shot CLIP benchmark."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from anomalib.models import WinClip
from anomalib.models.image.winclip.prompting import (
    ANOMALOUS_STATES,
    NORMAL_STATES,
    TEMPLATES,
    create_prompt_ensemble,
)
from anomalib.models.image.winclip.torch_model import WinClipModel
from torch.utils.data import DataLoader

from research.benchmarks.anomalib_data import ImageBatch, load_split_dataloaders
from research.benchmarks.patchcore_runner import (
    compute_normal_threshold,
    predict_on_dataloader,
    summarize_val_stats,
)
from research.benchmarks.profiler import ProfileResult, profile_inference, resolve_device_string
from research.common.config import (
    ExperimentConfig,
    collect_env_versions,
    config_hash,
    config_to_dict,
    get_git_sha,
    write_run_metadata,
)
from research.common.results import (
    DEFAULT_RESULTS_PATH,
    ResultRow,
    append_result_row,
    utc_timestamp_iso,
)
from research.common.seed import set_seed
from research.metrics import (
    compute_aupro,
    compute_f1_max,
    compute_image_auroc,
    compute_pixel_auroc,
)

CLIP_IMAGE_SIZE = 240
CLIP_BACKBONE_ALIASES = frozenset({"ViT-B-16-plus-240", "clip_vit_b_16_plus_240"})
CLIP_NORMALIZE_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_NORMALIZE_STD = (0.26862954, 0.26130258, 0.27577711)
_NORM_TOL = 1e-4


def _parse_scales(raw_scales: Any) -> tuple[int, ...]:
    if not isinstance(raw_scales, Sequence) or isinstance(raw_scales, (str, bytes)):
        raise ValueError(
            f"model.params.scales must be a sequence of positive ints, got {raw_scales!r}"
        )
    if len(raw_scales) == 0:
        raise ValueError("model.params.scales must not be empty")
    parsed: list[int] = []
    for item in raw_scales:
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            raise ValueError(f"Each entry in model.params.scales must be an int >= 1, got {item!r}")
        parsed.append(int(item))
    return tuple(parsed)


def _resolve_class_name(cfg: ExperimentConfig) -> str:
    raw = cfg.model.params.get("class_name", cfg.data.category)
    class_name = str(raw).strip()
    if not class_name:
        raise ValueError("WinCLIP class_name must be a non-empty string")
    return class_name


def _close_tuple(actual: tuple[float, float, float], expected: tuple[float, float, float]) -> bool:
    return all(
        math.isclose(a, b, rel_tol=0.0, abs_tol=_NORM_TOL)
        for a, b in zip(actual, expected, strict=True)
    )


def validate_winclip_config(cfg: ExperimentConfig) -> None:
    """Validate ``WinClip``-specific preprocessing, prompt class, and window-scale constraints."""
    if cfg.model.name != "winclip":
        raise ValueError(
            f"run_winclip_experiment requires model.name == 'winclip', got {cfg.model.name!r}"
        )
    if cfg.model.backbone not in CLIP_BACKBONE_ALIASES:
        raise ValueError(
            "Anomalib WinCLIP uses fixed ViT-B-16-plus-240 backbone; "
            f"got unsupported model.backbone={cfg.model.backbone!r}"
        )
    pretrained = str(cfg.model.params.get("pretrained", "laion400m_e31"))
    if pretrained != "laion400m_e31":
        raise ValueError(f"Anomalib WinCLIP uses pretrained='laion400m_e31', got {pretrained!r}")
    if cfg.preprocess.resize != CLIP_IMAGE_SIZE or cfg.preprocess.crop_size != CLIP_IMAGE_SIZE:
        raise ValueError(
            "WinCLIP requires fixed 240x240 input without center cropping "
            f"(resize={CLIP_IMAGE_SIZE}, crop_size={CLIP_IMAGE_SIZE}); "
            f"got resize={cfg.preprocess.resize}, crop_size={cfg.preprocess.crop_size}"
        )
    if not _close_tuple(cfg.preprocess.normalize_mean, CLIP_NORMALIZE_MEAN) or not _close_tuple(
        cfg.preprocess.normalize_std, CLIP_NORMALIZE_STD
    ):
        raise ValueError(
            "WinCLIP requires OpenCLIP normalization "
            f"(mean={CLIP_NORMALIZE_MEAN}, std={CLIP_NORMALIZE_STD}), "
            f"got mean={cfg.preprocess.normalize_mean}, std={cfg.preprocess.normalize_std}"
        )
    if isinstance(cfg.data.k_shot, bool):
        raise ValueError("data.k_shot must not be a boolean")
    _parse_scales(cfg.model.params.get("scales", (2, 3)))
    _resolve_class_name(cfg)


def get_winclip_prompt_set(class_name: str) -> dict[str, Any]:
    """Return the exact Anomalib compositional prompt ensemble for ``class_name``."""
    normal_prompts, anomalous_prompts = create_prompt_ensemble(class_name)
    return {
        "class_name": class_name,
        "normal_states": list(NORMAL_STATES),
        "anomalous_states": list(ANOMALOUS_STATES),
        "templates": list(TEMPLATES),
        "normal_prompts": list(normal_prompts),
        "anomalous_prompts": list(anomalous_prompts),
        "num_normal_prompts": len(normal_prompts),
        "num_anomalous_prompts": len(anomalous_prompts),
    }


def build_winclip_model(cfg: ExperimentConfig) -> WinClip:
    """Instantiate Anomalib ``WinClip`` with external aligned 240x240 CLIP preprocessing."""
    validate_winclip_config(cfg)
    scales = _parse_scales(cfg.model.params.get("scales", (2, 3)))
    class_name = _resolve_class_name(cfg)
    k_shot_arg = (
        0 if cfg.data.k_shot == 0 else (1 if cfg.data.k_shot == "full" else int(cfg.data.k_shot))
    )
    return WinClip(
        class_name=class_name,
        k_shot=k_shot_arg,
        scales=scales,
        pre_processor=False,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    )


def collect_reference_images(
    train_fit_loader: DataLoader[ImageBatch] | None,
    *,
    expected_k_shot: int | str,
) -> torch.Tensor | None:
    """Collect normal-only reference images from ``train_fit`` when ``k_shot != 0``."""
    if expected_k_shot == 0:
        return None
    if train_fit_loader is None:
        raise ValueError(
            f"WinCLIP few-shot mode (k_shot={expected_k_shot!r}) requires "
            "non-empty train_fit samples"
        )
    image_batches: list[torch.Tensor] = []
    for batch in train_fit_loader:
        labels = batch.gt_label
        if labels is not None and bool(torch.any(labels.bool())):
            raise ValueError("WinCLIP reference split contained non-normal labels")
        if batch.image is None:
            raise ValueError("WinCLIP reference batch had empty image tensor")
        image_batches.append(batch.image.detach().cpu())
    if not image_batches:
        raise ValueError("WinCLIP train_fit dataloader yielded zero batches")
    ref_images = torch.cat(image_batches, dim=0)
    if isinstance(expected_k_shot, int) and ref_images.shape[0] != expected_k_shot:
        raise ValueError(
            f"Expected {expected_k_shot} reference image(s) for WinCLIP few-shot mode, "
            f"got {ref_images.shape[0]}"
        )
    return ref_images


def save_winclip_artifacts(
    artifact_dir: Path,
    model: WinClip,
    cfg: ExperimentConfig,
    val_stats: dict[str, Any],
    val_scores: np.ndarray,
    prompt_info: dict[str, Any],
    *,
    git_sha: str,
    setup_time_s: float,
) -> Path:
    """Save lightweight WinCLIP prompt/reference state, stats, prompts, and thresholds."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    class_name = prompt_info["class_name"]
    winclip_model = cast(WinClipModel, model.model)

    model_path = artifact_dir / "model.pt"
    visual_embeddings = (
        [emb.detach().cpu() for emb in winclip_model.visual_embeddings]
        if int(winclip_model.k_shot) > 0
        else []
    )
    patch_embeddings = (
        winclip_model.patch_embeddings.detach().cpu()
        if int(winclip_model.k_shot) > 0
        else torch.empty(0)
    )
    torch.save(
        {
            "model_name": cfg.model.name,
            "backbone": cfg.model.backbone,
            "clip_backbone": winclip_model.backbone,
            "clip_pretrained": winclip_model.pretrained,
            "class_name": class_name,
            "k_shot": int(winclip_model.k_shot),
            "scales": list(winclip_model.scales),
            "grid_size": list(winclip_model.grid_size),
            "temperature": float(winclip_model.temperature),
            "preprocess": config_to_dict(cfg)["preprocess"],
            "text_embeddings": winclip_model.text_embeddings.detach().cpu(),
            "visual_embeddings": visual_embeddings,
            "patch_embeddings": patch_embeddings,
        },
        model_path,
    )

    val_p99 = compute_normal_threshold(val_scores, method="val_p99")
    mean_3std = compute_normal_threshold(val_scores, method="mean_3std")
    chosen = val_p99 if cfg.threshold_method == "val_p99" else mean_3std
    if not math.isfinite(chosen):
        raise ValueError(f"Non-finite derived threshold: {chosen}")

    (artifact_dir / "prompts.json").write_text(
        json.dumps(prompt_info, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (artifact_dir / "stats.json").write_text(
        json.dumps(val_stats, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (artifact_dir / "threshold.json").write_text(
        json.dumps(
            {
                "method": cfg.threshold_method,
                "threshold": chosen,
                "val_p99": val_p99,
                "mean_3std": mean_3std,
                "source": "val_normal",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (artifact_dir / "meta.json").write_text(
        json.dumps(
            {
                "config_hash": config_hash(cfg),
                "git_sha": git_sha,
                "dataset": cfg.data.dataset,
                "category": cfg.data.category,
                "class_name": class_name,
                "k_shot": cfg.data.k_shot,
                "scales": list(winclip_model.scales),
                "num_normal_prompts": prompt_info["num_normal_prompts"],
                "num_anomalous_prompts": prompt_info["num_anomalous_prompts"],
                "seed": cfg.seed,
                "model": cfg.model.name,
                "backbone": cfg.model.backbone,
                "setup_time_s": setup_time_s,
                "created_at": utc_timestamp_iso(),
                "env": collect_env_versions(),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return model_path


def run_winclip_experiment(
    cfg: ExperimentConfig,
    *,
    artifact_root: Path = Path("artifacts"),
    device: str | None = None,
    write_results: bool = True,
    results_path: str | Path | None = None,
    profile: bool = False,
    warmup_runs: int = 10,
    timed_runs: int = 100,
    model_override: WinClip | None = None,
) -> ResultRow:
    """Run zero-shot or k-shot WinCLIP setup, val_normal calibration, and test eval."""
    validate_winclip_config(cfg)
    set_seed(cfg.seed, deterministic=cfg.deterministic)
    exec_device, hw_desc = resolve_device_string(device)
    torch_device = torch.device(exec_device)

    run_stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base_run_id = f"{cfg.experiment_name}_{run_stamp}_{config_hash(cfg)[:6]}"
    run_id = base_run_id
    run_dir = Path(cfg.output_dir) / run_id
    suffix = 1
    while run_dir.exists():
        suffix += 1
        run_id = f"{base_run_id}_{suffix}"
        run_dir = Path(cfg.output_dir) / run_id
    write_run_metadata(cfg, run_dir)
    git_sha = get_git_sha()

    params = cfg.model.params
    batch_size = int(params.get("batch_size", 16))
    num_workers = int(params.get("num_workers", 0))
    splits = load_split_dataloaders(
        cfg,
        batch_size=batch_size,
        eval_batch_size=batch_size,
        train_shuffle=False,
        num_workers=num_workers,
    )

    class_name = _resolve_class_name(cfg)
    prompt_info = get_winclip_prompt_set(class_name)
    ref_images = collect_reference_images(splits.train_fit, expected_k_shot=cfg.data.k_shot)

    model = model_override if model_override is not None else build_winclip_model(cfg)
    winclip_model = cast(WinClipModel, model.model)
    grid_min = min(int(dim) for dim in winclip_model.grid_size)
    if max(int(scale) for scale in winclip_model.scales) > grid_min:
        raise ValueError(
            f"WinCLIP scale {max(winclip_model.scales)} exceeds "
            f"patch grid size {winclip_model.grid_size}"
        )

    model = model.to(torch_device)
    model.eval()
    winclip_model = cast(WinClipModel, model.model)
    if ref_images is None:
        # Reset any prior reference state if a model instance was injected for testing.
        winclip_model.reference_images = None
        winclip_model.k_shot = 0

    t_setup_start = time.perf_counter()
    with torch.inference_mode():
        winclip_model.setup(
            class_name,
            ref_images.to(torch_device) if ref_images is not None else None,
        )
    setup_time_s = time.perf_counter() - t_setup_start
    model.k_shot = int(winclip_model.k_shot)
    model.class_name = class_name
    model.is_setup = True

    val_scores, val_maps, val_labels, _ = predict_on_dataloader(
        model, splits.val_normal, device=torch_device
    )
    if np.any(val_labels != 0):
        raise ValueError("Validation split contained non-normal labels")
    val_stats = summarize_val_stats(val_scores, val_maps)

    if cfg.data.k_shot == 0 and cfg.shift.corruption == "none":
        artifact_dir = Path(artifact_root) / cfg.model.name / cfg.data.dataset / cfg.data.category
    else:
        artifact_dir = run_dir / "artifacts"

    model_path = save_winclip_artifacts(
        artifact_dir,
        model,
        cfg,
        val_stats,
        val_scores,
        prompt_info,
        git_sha=git_sha,
        setup_time_s=setup_time_s,
    )
    model_size_mb = float(model_path.stat().st_size) / (1024.0 * 1024.0)

    test_scores, test_maps, test_labels, test_masks = predict_on_dataloader(
        model, splits.test, device=torch_device
    )

    prof: ProfileResult | None = None
    if profile:
        sample = torch.rand((1, 3, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE), dtype=torch.float32)
        prof = profile_inference(
            winclip_model,
            sample,
            device=exec_device,
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
            model=winclip_model,
            bank_path=model_path,
            fit_time_s=setup_time_s,
        )

    notes = (
        f"class_name={class_name},scales={list(winclip_model.scales)},"
        f"n_prompts={prompt_info['num_normal_prompts']}+{prompt_info['num_anomalous_prompts']},"
        f"n_ref={int(winclip_model.k_shot)},n_val={len(splits.val_records)},"
        f"n_test={len(splits.test_records)},setup_time_s={setup_time_s:.2f}"
    )
    if prof is not None:
        notes = f"{notes},params={prof.param_count}"

    row = ResultRow(
        run_id=run_id,
        git_sha=git_sha,
        timestamp=utc_timestamp_iso(),
        model=cfg.model.name,
        backbone=cfg.model.backbone,
        dataset=cfg.data.dataset,
        category=cfg.data.category,
        k_shot=cfg.data.k_shot,
        seed=cfg.seed,
        shift=cfg.shift.corruption,
        severity=cfg.shift.severity,
        fusion=cfg.fusion.method,
        fusion_signals="+".join(cfg.fusion.signals),
        threshold_type=cfg.threshold_method,
        device=hw_desc,
        image_auroc=compute_image_auroc(test_labels, test_scores),
        pixel_auroc=compute_pixel_auroc(test_masks, test_maps),
        aupro=compute_aupro(test_masks, test_maps),
        f1_max_image=compute_f1_max(test_labels, test_scores),
        f1_max_pixel=compute_f1_max(test_masks, test_maps),
        latency_ms_p50=prof.latency_ms_p50 if prof is not None else None,
        latency_ms_p95=prof.latency_ms_p95 if prof is not None else None,
        peak_mem_mb=prof.peak_mem_mb if prof is not None else None,
        bank_size_mb=prof.bank_size_mb if prof is not None else model_size_mb,
        notes=notes,
    )

    if write_results:
        target_csv = Path(results_path) if results_path is not None else Path(cfg.results_csv)
        if results_path is None and not cfg.results_csv:
            target_csv = DEFAULT_RESULTS_PATH
        append_result_row(row, target_csv)

    return row
