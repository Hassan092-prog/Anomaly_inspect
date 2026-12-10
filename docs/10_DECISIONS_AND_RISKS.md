# 10. Decisions and Risks

## 1. Decision log (ADRs)

Format: ID, status, context, decision, consequences. Add new entries at the bottom; never rewrite history, supersede instead.

### ADR-001. Use Anomalib for baselines
**Status:** accepted. **Context:** PatchCore, EfficientAD and WinCLIP are available with consistent data/metric plumbing. **Decision:** use Anomalib for the three baselines; pin one version. **Consequences:** faster progress and trusted reference behavior; API churn between versions requires pinning and adapter wrappers.

### ADR-002. Custom per-layer PatchCore for the fusion work
**Status:** accepted. **Context:** Anomalib's PatchCore concatenates layers into one memory bank, which hides per-scale maps. **Decision:** implement a lightweight per-layer PatchCore in `research/fusion/` and validate it against Anomalib (sanity check). **Consequences:** more code to own and test; necessary for the contribution.

### ADR-003. WinCLIP is the required vision-language baseline; AnomalyCLIP is a stretch
**Status:** accepted. **Context:** WinCLIP ships in Anomalib; AnomalyCLIP would need an external implementation with its own dependencies and training/prompt-learning setup. **Decision:** required VLM baseline = WinCLIP; add AnomalyCLIP only if schedule allows. **Consequences:** resume bullets mention WinCLIP unless AnomalyCLIP is actually run. (This corrects an earlier assumption that Anomalib covered both.)

### ADR-004. Images on filesystem, metadata in PostgreSQL
**Status:** accepted. **Decision:** store paths in DB, files on a volume. **Consequences:** simple and fast; swap storage backend later behind the `storage` module.

### ADR-005. Inference runs in a threadpool inside the API process
**Status:** accepted for MVP. **Decision:** `asyncio.to_thread`; revisit with a worker (RQ/Celery) if concurrency matters. **Consequences:** simplest Compose; blocking risk under heavy load is documented.

### ADR-006. Validation split carved from normal training images
**Status:** accepted. **Decision:** 15% fixed-seed val-normal for stats, thresholds, calibration. **Consequences:** slightly less training data; avoids test leakage.

### ADR-007. Oracle metrics are labeled
**Status:** accepted. **Decision:** F1-max is oracle; deployment thresholds are normal-only. Both appear but are never conflated.

### ADR-008. Results are append-only CSV with a versioned schema
**Status:** accepted. **Decision:** `results/results.csv`, schema per `05`. **Consequences:** every figure regenerates from one file; schema changes require a protocol version bump.

### ADR-009. Dependency and tooling choices
**Status:** partially accepted (`uv` chosen; worker & hosting open). **Context:** Need reproducible Python 3.11 pins across CPU dev (`homehp`), Colab/Kaggle GPU, and Docker backend. **Decision:** use `uv` (`uv pip compile`) to compile pinned `requirements-research.txt` (CUDA/PyPI), `requirements-research-cpu.txt` (CPU PyTorch index), and `requirements-backend.txt`. Celery vs none and demo hosting target remain open until Sprints 8/10. **Consequences:** fast local installs and standard `pip install -r` compatibility in Colab and Dockerfiles.

### ADR-010. Custom AUPRO uses 8-connectivity, exact global sort, and fail-loud validation
**Status:** accepted (`T-007`). **Context:** Both `anomalib==2.7.1` CPU (`cv2.connectedComponents`) and GPU (`kornia.contrib.connected_components`) label 8-connected components, whereas Anomalib silently returns `0.0` on degenerate inputs. **Decision:** `research/metrics/aupro.py` uses `skimage.measure.label(..., connectivity=2)` (8-connected default, `1` optional), exact global descending sort + trapezoidal integration with `f2 > f1` interpolation guard, and raises `ValueError` on empty/non-binary/non-finite/single-class inputs. **Consequences:** matches Anomalib `_AUPRO` within `<= 1e-5` on synthetic and real `mvtec/bottle` masks while failing loudly on malformed batches.

### ADR-011. Bypass Anomalib DataModule splits and default PreProcessor crop behavior
**Status:** accepted (`T-010` prep). **Context:** Inspecting `anomalib==2.7.1` revealed that `MVTecAD` and `Visa` both default `val_split_mode=ValSplitMode.SAME_AS_TEST`, `Patchcore` default `pre_processor=True` omits center-cropping (`center_crop_size=None`), and `Engine` defaults `default_root_dir="results"`. **Decision:** runners feed pre-aligned tensors from `research/data/datasets.py` and `data/splits/` with `pre_processor=False` (or explicit `256 -> 224` crop config) and route Lightning outputs to `runs/`, never `results/`. **Consequences:** prevents test leakage, mask misalignment, and `results/` pollution across baselines.

### ADR-012. Baseline runner contracts & lightweight artifact storage for EfficientAD-S and WinCLIP
**Status:** accepted (`T-011`, `T-012`). **Context:** `EfficientAd` (`2.7.1`) applies ImageNet normalization internally inside PDN forward passes, enforces `crop_size >= 256` and `train_batch_size == 1`, and uses `StepLR` (which crashes when total steps `< 2`). `WinClip` (`2.7.1`) fixes `ViT-B-16-plus-240` (`laion400m_e31`) at `240x240` with OpenCLIP normalization, zero-shot text prompts (`147` normal + `84` anomalous in `docs/WINCLIP_PROMPTS.md`), and optional `k`-shot visual references from `train_fit` (`ImageBatch.gt_label`). **Decision:** fail loud in config validation on mismatched preprocessing, scales, backbone names, or single-step bounds; store canonical WinCLIP zero-shot state (`text_embeddings`, `prompts.json`, thresholds) at `artifacts/winclip/{dataset}/{category}/` without duplicating ~800 MB OpenCLIP backbone weights; and isolate few-shot/shifted artifacts under `runs/{run_id}/artifacts/`. **Consequences:** guarantees consistent schemas across `Patchcore`, `EfficientAd`, and `WinClip` ahead of the `T-013` sweep orchestrator.

### ADR-013. EfficientAD-S uses a short training budget (≤ 2,000 steps), not the paper's 70,000
**Status:** accepted by the owner on 2026-12-10 (`T-011`). **Context:** the EfficientAD paper trains for 70,000 iterations (arXiv 2303.14535, Appendix A.1, Algorithm 1), and Anomalib's example config uses `max_steps: 70000` (`examples/configs/model/efficient_ad.yaml`). `research/configs/efficientad_bottle.yaml` sets `max_epochs: 10` and `max_steps: 2000`; Lightning stops at whichever comes first, so a category trains for `min(2000, 10 × |train_fit|)` steps at batch size 1 (e.g. 1,780 for MVTec `bottle`). The GPU speed probe on a Colab T4 (`research/benchmarks/efficientad_speed_probe.py`, output in `runs/logs/efficientad_speed_probe.csv`, 2026-12-10) measured 0.71 s per training step with the runners' deterministic settings and 0.66 s without them, i.e. roughly 13–14 GPU hours per category at 70,000 steps. That does not fit the free-tier daily T4 allowance (risk R1) for 15 MVTec categories. **Decision:** keep the existing budget unchanged for every EfficientAD-S category so all its rows are produced by one configuration, and keep deterministic settings (they cost only ~3–8% here). **Consequences:** EfficientAD-S rows in `results/results.csv` are a short-schedule variant and are not expected to reproduce the paper's numbers; the `05` §6 reproduction check reports EfficientAD deltas with this ADR as the documented reason. Its measured fp32, batch-1 T4 latency is not comparable to the paper's fp16 RTX A6000 figure; why the T4 forward is slow is being profiled separately (`--torch-profile`). Revisit if more GPU budget becomes available; a longer schedule would need a new run identity, because `SweepKey` would otherwise skip the existing rows.

## 2. Risk register

| # | Risk | Likelihood | Impact | Mitigation | Trigger to act |
|---|---|---|---|---|---|
| R1 | Colab/Kaggle GPU limits slow benchmark sweeps | High | Medium | Cache features; run categories in resumable batches; EfficientAD on fewer categories if needed | Sweep time over plan by 30% |
| R2 | Anomalib version changes break adapters | Medium | Medium | Pin; wrapper layer; reproduction check after any upgrade | Any import or API error after install |
| R3 | Custom per-layer PatchCore does not match Anomalib | Medium | High | Sanity check early (T-031); debug before building fusion on top | Delta over about 2 points on a category |
| R4 | Fusion shows no improvement | Medium | Medium | Pre-registered decision rule; honest null-result analysis; signal diagnostics | After Sprint 6 ablations |
| R5 | Test leakage through tuning | Medium | Very high | Val-normal only; leakage test; code review checklist | Any result that looks "too good" |
| R6 | Agent-generated code is subtly wrong (metrics, splits) | High | Very high | Owner-verify tasks; independent tests; cross-checks vs reference implementations | Any metric mismatch |
| R7 | Memory bank too large for demo hosting | Medium | Medium | Smaller coreset ratio; fewer categories in the demo; EfficientAD for the hosted demo; recorded video fallback | Container memory exceeded |
| R8 | Dataset license constraints on demo | Medium | Low | Sample images only with attribution; no redistribution of full dataset | Before publishing |
| R9 | Schedule slip | High | Medium | Cut list below; keep S4-S6 (robustness & fusion) intact | Velocity <60% for 2 consecutive sprints |
| R10 | Scope creep (extra datasets, models, UI polish) | High | Medium | Non-goals in `00`; log ideas in a "later" list | New idea during a sprint |
| R11 | EfficientAD training instability or long runtime | Medium | Low | Use S variant; limit categories; document failures | Training diverges on a category |
| R12 | Overclaiming in resume/report | Medium | High | Numbers only from `results/`; claims reviewed against `04` decision rules | Before publishing |

## 3. Cut list (in order of what to cut first)

1. VisA down to 6 categories, then to a single smoke-test category.
2. CLIP text-label explanation (T-042).
3. Dashboard down to two charts.
4. ONNX stretch (T-075).
5. Benchmarks and Models pages (keep Inspect and History).
6. EfficientAD on a category subset (document which).
7. Hosted demo, replaced by a recorded walkthrough.

**Never cut:** metric correctness tests, the shift evaluation, the fusion ablations, the reproduction checks, the README and results traceability.

## 4. Ideas parking lot (do not build now)

Ensemble across models, per-pixel confidence weighting beyond the basic variant, active learning from feedback, adaptive thresholds from live data, additional datasets, multi-class unified models, real camera integration.

## 5. Dependency tracking

When a dependency is added or its version changes, update this section.

| Package | Pinned version | Purpose | Added in task |
|---|---|---|---|
| ruff | 0.17.6 | Lint and formatting | T-001 |
| pytest | 9.2.0 | Unit and integration test runner (updated in T-002 for `pytest-asyncio`) | T-001 |
| mypy | 1.20.2 | Light static type checking | T-001 |
| anomalib | 2.7.1 | Baselines (`Patchcore`, `EfficientAd`, `WinClip`) via `anomalib[clip]` | T-002 |
| torch | 2.15.0 (`+cpu` locally) | Deep learning framework | T-002 |
| torchvision | 0.29.2 (`+cpu` locally) | Vision backbones and transforms | T-002 |
| faiss-cpu | 1.16.0 | Memory bank kNN search | T-002 |
| scikit-learn | 1.9.1 | AUROC and precision-recall (`F1-max`) metrics | T-002 / T-006 |
| scikit-image | 0.26.0 | 2D connected components for `AUPRO` | T-002 / T-007 |
| opencv-python-headless | 5.1.0.95 | Image resizing and mask preprocessing | T-002 / T-004 |
| fastapi | 0.165.0 | Backend API (`requirements-backend.txt`) | T-002 |
| pydantic | 2.14.4 | Schema validation (`requirements-backend.txt`) | T-002 |
| sqlalchemy | 2.1.9 | ORM and async DB access (`requirements-backend.txt`) | T-002 |
| react | TBD | Frontend | T-060 |

Fill in exact versions as they are pinned. This table is a quick reference; the lockfiles are the real source of truth.
