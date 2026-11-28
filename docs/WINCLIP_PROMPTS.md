# WinCLIP Compositional Prompt Ensemble (`T-012`)

This document records the exact compositional prompt set used by the WinCLIP benchmark runner (`research/benchmarks/winclip_runner.py`), matching Anomalib `2.7.1` (`anomalib.models.image.winclip.prompting.create_prompt_ensemble`).

## How Prompts Are Constructed

For a target class name `c` (defaulting to `cfg.data.category`, optionally overridden via `model.params.class_name` for clearer semantic nouns such as `"printed circuit board"` instead of `"pcb1"`):

1. Every state template in `NORMAL_STATES` or `ANOMALOUS_STATES` is formatted with `c`.
2. Every formatted state string is inserted into every image-framing template in `TEMPLATES`.
3. CLIP encodes and L2-normalizes each prompt string via OpenCLIP (`ViT-B-16-plus-240`, pretrained tag `laion400m_e31`), then averages embeddings across all normal prompts and across all anomalous prompts into a `[2, D]` prototype tensor `(normal_prototype, anomalous_prototype)`.

At runtime, each WinCLIP run also writes the exact resolved prompt lists (`normal_prompts`, `anomalous_prompts`, counts, `class_name`) into `<artifact_dir>/prompts.json`.

## State Descriptors

### `NORMAL_STATES` (7)

- `{}`
- `flawless {}`
- `perfect {}`
- `unblemished {}`
- `{} without flaw`
- `{} without defect`
- `{} without damage`

### `ANOMALOUS_STATES` (4)

- `damaged {}`
- `{} with flaw`
- `{} with defect`
- `{} with damage`

## Image Framing `TEMPLATES` (21)

Note: Anomalib `2.7.1`'s `TEMPLATES` list preserves the original WinCLIP table of 21 framing templates (including two identical `"a jpeg corrupted photo of the {}."` entries from upstream Anomalib):

1. `a cropped photo of the {}.`
2. `a close-up photo of a {}.`
3. `a close-up photo of the {}.`
4. `a bright photo of a {}.`
5. `a bright photo of the {}.`
6. `a dark photo of the {}.`
7. `a dark photo of a {}.`
8. `a jpeg corrupted photo of the {}.`
9. `a jpeg corrupted photo of the {}.`
10. `a blurry photo of the {}.`
11. `a blurry photo of a {}.`
12. `a photo of a {}.`
13. `a photo of the {}.`
14. `a photo of a small {}.`
15. `a photo of the small {}.`
16. `a photo of a large {}.`
17. `a photo of the large {}.`
18. `a photo of the {} for visual inspection.`
19. `a photo of a {} for visual inspection.`
20. `a photo of the {} for anomaly detection.`
21. `a photo of a {} for anomaly detection.`

## Resulting Ensemble Sizes

- **Normal prompts per category:** `7 × 21 = 147`
- **Anomalous prompts per category:** `4 × 21 = 84`
- **Total prompts encoded per category:** `231`

## Multi-Scale Window & Few-Shot Configuration

- **CLIP backbone:** `ViT-B-16-plus-240` (`laion400m_e31`), fixed input resolution `240 × 240`, OpenCLIP normalization `mean=(0.48145466, 0.4578275, 0.40821073)`, `std=(0.26862954, 0.26130258, 0.27577711)`.
- **Window scales:** `(2, 3)` (harmonic aggregation over `2×2` and `3×3` patch windows plus full-image CLS scale).
- **Zero-shot (`k_shot = 0`):** uses only text prompt prototypes; no training images are accessed.
- **Few-shot (`k_shot > 0`):** samples `k` normal reference images strictly from `data/splits/` training records (seeded, never validation or test) and averages multi-scale visual association scores with the zero-shot text scores.
- **Threshold calibration:** always computed exclusively from `val_normal` (`val_p99` / `mean_3std`), never from test images.
