"""Unit tests for the Anomalib WinCLIP runner (``T-012``)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import anomalib.models.image.winclip.torch_model as winclip_torch_module
import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from research.benchmarks.run import run_from_config
from research.benchmarks.winclip_runner import (
    CLIP_IMAGE_SIZE,
    CLIP_NORMALIZE_MEAN,
    CLIP_NORMALIZE_STD,
    get_winclip_prompt_set,
    run_winclip_experiment,
    validate_winclip_config,
)
from research.common.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    PreprocessConfig,
    load_config,
)
from research.common.results import read_results


class _FakeVisual(nn.Module):
    """Minimal ViT-like CLIP visual stub compatible with Anomalib WinClipModel hooks."""

    def __init__(self, grid_size: tuple[int, int] = (12, 12), embed_dim: int = 8) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.output_tokens = True
        self.patch_size = CLIP_IMAGE_SIZE // grid_size[0]
        self.embed_dim = embed_dim
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.patch_dropout = nn.Identity()
        self.ln_pre = nn.Identity()
        self.transformer = nn.Identity()
        self.ln_post = nn.Identity()
        self.proj = nn.Parameter(torch.eye(embed_dim))
        self.avg_pool = nn.AvgPool2d(kernel_size=self.patch_size, stride=self.patch_size)

    def _global_pool(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return x[:, 0, :], x[:, 1:, :]

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        pooled = self.avg_pool(images)  # (N, 3, grid_h, grid_w)
        n = pooled.shape[0]
        patches = pooled.flatten(2).transpose(1, 2)  # (N, P, 3)
        pad = torch.zeros((n, patches.shape[1], self.embed_dim - 3), device=images.device)
        patch_tokens = torch.cat([patches, pad], dim=-1)
        cls = patch_tokens.mean(dim=1, keepdim=True)
        return torch.cat([cls, patch_tokens], dim=1)


class _FakeOpenCLIP(nn.Module):
    """Deterministic lightweight OpenCLIP stub matching WinClipModel expectations."""

    def __init__(self, grid_size: tuple[int, int] = (12, 12), embed_dim: int = 8) -> None:
        super().__init__()
        self.visual = _FakeVisual(grid_size=grid_size, embed_dim=embed_dim)
        self.text_scale = nn.Parameter(torch.ones(1))

    def encode_image(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.visual.forward_features(images)
        tokens = self.visual.patch_dropout(tokens)
        tokens = self.visual.ln_pre(tokens)
        tokens = self.visual.transformer(tokens.permute(1, 0, 2)).permute(1, 0, 2)
        tokens = self.visual.ln_post(tokens)
        pooled, patches = self.visual._global_pool(tokens)
        if self.visual.proj is not None:
            pooled = pooled @ self.visual.proj
            patches = patches @ self.visual.proj
        return pooled, patches

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        # Tokens encode normal=0 vs anomalous=1 via column 0 so zero-shot scores separate defects.
        dim = self.visual.embed_dim
        out = torch.zeros((tokens.shape[0], dim), device=tokens.device, dtype=torch.float32)
        is_anom = (tokens[:, 0] > 0).float()
        # Bright square anomalies have high positive normalized channel values in channels 0..2.
        out[:, :3] = is_anom.unsqueeze(-1) * 1.0 + (1.0 - is_anom.unsqueeze(-1)) * (-1.0)
        return out * self.text_scale


def _patch_fake_open_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_create_model_and_transforms(
        _backbone: str, pretrained: str | None = None
    ) -> tuple[_FakeOpenCLIP, None, nn.Identity]:
        del pretrained
        return _FakeOpenCLIP(), None, nn.Identity()

    def _fake_tokenize(prompts: list[str]) -> torch.Tensor:
        rows = []
        for prompt in prompts:
            low = prompt.lower()
            is_anom = any(
                word in low for word in ("damaged", "with flaw", "with defect", "with damage")
            )
            rows.append([1 if is_anom else 0, len(prompt)])
        return torch.tensor(rows, dtype=torch.long)

    monkeypatch.setattr(
        winclip_torch_module.open_clip,
        "create_model_and_transforms",
        _fake_create_model_and_transforms,
    )
    monkeypatch.setattr(winclip_torch_module, "tokenize", _fake_tokenize)


def _write_png(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def _create_synthetic_mvtec_240(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    cat_dir = data_dir / "mvtec_ad" / "bottle"
    size = CLIP_IMAGE_SIZE
    rng = np.random.default_rng(23)

    for idx in range(6):
        img = np.full((size, size, 3), 80, dtype=np.uint8)
        noise = rng.integers(-3, 4, size=(size, size, 3), dtype=np.int16)
        arr = np.clip(img + noise, 0, 255).astype(np.uint8)
        _write_png(cat_dir / "train" / "good" / f"{idx:03d}.png", arr)

    for idx in range(2):
        normal = np.full((size, size, 3), 80, dtype=np.uint8)
        _write_png(cat_dir / "test" / "good" / f"{idx:03d}.png", normal)

    for idx in range(2):
        anom = np.full((size, size, 3), 80, dtype=np.uint8)
        anom[80:160, 80:160, :] = 245
        mask = np.zeros((size, size), dtype=np.uint8)
        mask[80:160, 80:160] = 255
        _write_png(cat_dir / "test" / "broken_large" / f"{idx:03d}.png", anom)
        _write_png(cat_dir / "ground_truth" / "broken_large" / f"{idx:03d}_mask.png", mask)

    return data_dir


def test_winclip_bottle_config_and_prompt_set() -> None:
    """Checked-in WinCLIP config and prompt ensemble match Anomalib ViT-B-16-plus-240."""
    cfg = load_config("research/configs/winclip_bottle.yaml")
    assert cfg.model.name == "winclip"
    assert cfg.data.k_shot == 0
    assert cfg.preprocess.resize == CLIP_IMAGE_SIZE
    assert cfg.preprocess.crop_size == CLIP_IMAGE_SIZE
    validate_winclip_config(cfg)

    prompt_set = get_winclip_prompt_set("bottle")
    assert prompt_set["num_normal_prompts"] == 7 * 21
    assert prompt_set["num_anomalous_prompts"] == 4 * 21
    assert "a photo of a bottle." in prompt_set["normal_prompts"]
    assert "a photo of a damaged bottle." in prompt_set["anomalous_prompts"]


def test_winclip_rejects_invalid_size_norm_or_scales() -> None:
    """Reject non-240 input geometry, ImageNet normalization, and bad scale tuples."""
    base = load_config("research/configs/winclip_bottle.yaml")

    bad_crop = replace(
        base,
        preprocess=PreprocessConfig(
            resize=256,
            crop_size=224,
            normalize_mean=CLIP_NORMALIZE_MEAN,
            normalize_std=CLIP_NORMALIZE_STD,
        ),
    )
    with pytest.raises(ValueError, match="240x240"):
        validate_winclip_config(bad_crop)

    bad_norm = replace(
        base,
        preprocess=PreprocessConfig(
            resize=CLIP_IMAGE_SIZE,
            crop_size=CLIP_IMAGE_SIZE,
            normalize_mean=(0.485, 0.456, 0.406),
            normalize_std=(0.229, 0.224, 0.225),
        ),
    )
    with pytest.raises(ValueError, match="OpenCLIP normalization"):
        validate_winclip_config(bad_norm)

    bad_scales = replace(
        base,
        model=replace(base.model, params={**base.model.params, "scales": []}),
    )
    with pytest.raises(ValueError, match="scales"):
        validate_winclip_config(bad_scales)

    bad_backbone = replace(
        base,
        model=replace(base.model, backbone="wide_resnet50_2"),
    )
    with pytest.raises(ValueError, match="ViT-B-16-plus-240"):
        validate_winclip_config(bad_backbone)

    bad_pretrained = replace(
        base,
        model=replace(base.model, params={**base.model.params, "pretrained": "openai"}),
    )
    with pytest.raises(ValueError, match="laion400m_e31"):
        validate_winclip_config(bad_pretrained)


def test_winclip_runner_zero_shot_and_few_shot_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-shot (k=0) and few-shot (k=2) WinCLIP runs write valid artifacts and CSV rows."""
    _patch_fake_open_clip(monkeypatch)
    data_dir = _create_synthetic_mvtec_240(tmp_path)
    results_csv = tmp_path / "results.csv"
    runs_dir = tmp_path / "runs"
    artifact_root = tmp_path / "artifacts"

    base_cfg = ExperimentConfig(
        experiment_name="synthetic_winclip_k0",
        seed=0,
        output_dir=str(runs_dir),
        results_csv=str(results_csv),
        data=DataConfig(dataset="mvtec", category="bottle", data_dir=str(data_dir), k_shot=0),
        preprocess=PreprocessConfig(
            resize=CLIP_IMAGE_SIZE,
            crop_size=CLIP_IMAGE_SIZE,
            normalize_mean=CLIP_NORMALIZE_MEAN,
            normalize_std=CLIP_NORMALIZE_STD,
        ),
        model=ModelConfig(
            name="winclip",
            backbone="ViT-B-16-plus-240",
            coreset_sampling_ratio=1.0,
            layers=(),
            params={
                "scales": (2, 3),
                "class_name": "bottle",
                "batch_size": 2,
                "num_workers": 0,
            },
        ),
    )

    zs_row = run_winclip_experiment(
        base_cfg,
        artifact_root=artifact_root,
        device="cpu",
        write_results=True,
        profile=True,
        warmup_runs=1,
        timed_runs=2,
    )
    assert zs_row.model == "winclip"
    assert zs_row.k_shot == 0
    assert zs_row.image_auroc is not None and zs_row.image_auroc >= 0.99
    assert zs_row.pixel_auroc is not None and zs_row.pixel_auroc >= 0.70
    assert zs_row.aupro is not None and zs_row.aupro > 0.0
    assert zs_row.latency_ms_p50 is not None and zs_row.latency_ms_p50 > 0.0
    assert "n_ref=0" in zs_row.notes

    zs_art_dir = artifact_root / "winclip" / "mvtec" / "bottle"
    for fname in ("model.pt", "prompts.json", "stats.json", "threshold.json", "meta.json"):
        assert (zs_art_dir / fname).is_file()
    prompts_payload = json.loads((zs_art_dir / "prompts.json").read_text(encoding="utf-8"))
    assert prompts_payload["num_normal_prompts"] == 147
    assert prompts_payload["num_anomalous_prompts"] == 84

    # Few-shot k=2 via run_from_config dispatch; artifacts live inside run_dir/artifacts.
    fs_cfg = replace(
        base_cfg,
        experiment_name="synthetic_winclip_k2",
        data=replace(base_cfg.data, k_shot=2),
    )
    fs_row = run_from_config(fs_cfg, device="cpu", write_results=True, profile=False)
    assert fs_row.model == "winclip"
    assert fs_row.k_shot == 2
    assert fs_row.image_auroc is not None and fs_row.image_auroc >= 0.99
    assert fs_row.pixel_auroc is not None and fs_row.pixel_auroc >= 0.70
    assert "n_ref=2" in fs_row.notes

    rows = read_results(results_csv)
    assert len(rows) == 2
    assert [row.k_shot for row in rows] == [0, 2]


@pytest.mark.slow
def test_winclip_mvtec_bottle_zero_shot_real(tmp_path: Path) -> None:
    """Real WinCLIP zero-shot integration test on MVTec bottle (requires OpenCLIP weights)."""
    data_dir = Path("data/mvtec_ad/bottle")
    if not data_dir.exists():
        pytest.skip("MVTec bottle dataset not staged locally")

    cfg = replace(
        load_config("research/configs/winclip_bottle.yaml"),
        output_dir=str(tmp_path / "runs"),
        results_csv=str(tmp_path / "results.csv"),
    )
    row = run_winclip_experiment(
        cfg,
        artifact_root=tmp_path / "artifacts",
        device="cpu",
        write_results=True,
        profile=False,
    )
    assert row.image_auroc is not None and row.image_auroc > 0.85
    assert row.pixel_auroc is not None and row.pixel_auroc > 0.70
