# Colab Runbook — Sprint 3 Baseline Sweep (`T-011` / `T-012` closeout)

Purpose: execute the real multi-category baseline runs that the Sprint 3 Definition of Done
requires, then close `T-011` and `T-012` with recorded numbers.

Everything in this runbook is resumable and idempotent. Nothing here changes metric code,
splits, seeds, or the results schema (`docs/05_EVALUATION_PROTOCOL.md`).

Sprint 3 DoD lines this run is meant to satisfy (`docs/07_ROADMAP.md`):

- [ ] EfficientAD-S and WinCLIP runners produce all metrics and valid results rows
- [ ] 5 MVTec categories reproduce reference numbers within ~1-2 points (deltas documented)
- [ ] Results for all 15 MVTec categories recorded; VisA on at least 6

The remaining two DoD lines (`make report`, resumable sweep) are already `DONE`.

---

## 0. Recommended path: `notebooks/sprint3_run_all.ipynb`

Once the datasets are staged on Drive (section 2), open `notebooks/sprint3_run_all.ipynb` in
Colab (*File → Open notebook → GitHub*), pick a **T4** runtime, and *Run all*. The notebook runs
sections 3–6 below for you, with three differences:

- **Datasets are read from the VM's local disk**, not through the Drive mount. They are copied
  from Drive once per VM (`stage_data_locally`); `artifacts/`, `runs/` and `results/` stay
  linked to Drive. Reading images through Drive leaves the GPU idle while it still uses credits.
- **It stops on a CPU runtime or on a GPU other than `EXPECTED_GPU`**, so CPU rows cannot block
  the GPU runs, and latency rows are not silently measured on mixed hardware.
- **`PHASE = "timing"`** first runs MVTec `bottle` only and records wall-clock per model in
  `runs/logs/notebook_timings.csv`. Use it to estimate the full sweep before setting
  `PHASE = "full"`. The timing rows are real results; the full phase skips them.

- **`RUN_EFFICIENTAD_SPEED_PROBE = True`** runs `research.benchmarks.efficientad_speed_probe`
  (~5 min, random inputs, writes `runs/logs/efficientad_speed_probe.csv`, never
  `results/results.csv`). It times EfficientAD-S with the runners' deterministic GPU settings
  versus non-deterministic ones, because the first T4 rows ran at ~245 ms/image and
  ~0.87 s/step, only ~3x faster than a 4-core CPU.

After a disconnect, reconnect and *Run all* again. The sections below remain the manual
equivalent and the reference for verification (section 6) and closeout (section 7).

Known limitation: `patchcore/mvtec/bottle` already has a CPU row (Sprint 2), so the sweep skips
it on GPU (`SweepKey` has no `device`). Its latency in the summary is CPU latency until that is
decided separately.

---

## 1. What runs, and how many jobs

| Config | Models | Categories | Jobs | Notes |
|---|---|---|---|---|
| `research/configs/sweep_mvtec_baselines.yaml` | PatchCore, EfficientAD-S, WinCLIP | 15 | 45 | 1 job already recorded (`patchcore/mvtec/bottle`), so 44 execute |
| `research/configs/sweep_visa_baselines.yaml` | PatchCore, EfficientAD-S, WinCLIP | 12 | 36 | VisA half of the DoD |

`k_shot` per model comes from the checked-in configs: `full` for PatchCore and EfficientAD-S,
`0` (zero-shot) for WinCLIP. Seeds: `0`. Shifts: none (clean baseline only).

Each executed job writes **one** combined metrics + profile CSV row (the initial CSV has 2 rows for `patchcore/mvtec/bottle` only because `T-010` ran before the `T-015` profiler existed). `make report` coalesces complementary rows automatically.

---

## 2. Stage the datasets on Google Drive (one-time, do this before any GPU session)

Target layout under `/MyDrive/Anomaly_inspect/`:

```text
data/
├── mvtec_ad/<category>/{train/good, test/*, ground_truth/*}     # 15 categories
├── imagenette/<wnid>/*.JPEG                                     # FLATTENED, see 2.3
├── visa/{split_csv/1cls.csv, <category>/Data/{Images,Masks}}    # 12 categories
└── splits/                                                      # generated, safe to regenerate
results/results.csv                                              # resume ledger, never delete
artifacts/                                                       # canonical clean/full artifacts
runs/                                                            # per-run metadata + logs
```

### 2.1 MVTec AD (~5 GB)

```bash
cd /content/drive/MyDrive/Anomaly_inspect/data
mkdir -p mvtec_ad
# Extract into mvtec_ad/ directly (some archives have no top-level wrapper folder)
tar -xf /path/to/mvtec_anomaly_detection.tar.xz -C mvtec_ad
# If extraction created a nested mvtec_ad/mvtec_anomaly_detection/ folder, flatten it:
# mv mvtec_ad/mvtec_anomaly_detection/* mvtec_ad/ && rmdir mvtec_ad/mvtec_anomaly_detection
```

Verify 15 category directories: `ls mvtec_ad | wc -l`.

### 2.2 VisA (1.80 GiB compressed / ~4 GB extracted)

> Size note: Official archive `VisA_20220922.tar` reports `Content-Length: 1929840640` (1.80 GiB) as of 2026-11-29 and extracts to ~4 GB.

```bash
cd /content/drive/MyDrive/Anomaly_inspect/data
mkdir -p visa
# Extract into visa/ directly (the archive may have no top-level wrapper folder)
tar -xf /path/to/VisA_20220922.tar -C visa
# If extraction created a nested visa/VisA_20220922/ folder, flatten it:
# mv visa/VisA_20220922/* visa/ && rmdir visa/VisA_20220922
```

The loader accepts either the official `visa/split_csv/1cls.csv` layout or a prepared
`visa/visa_pytorch/<category>/` layout (`research/data/datasets.py`).

### 2.3 ImageNette for EfficientAD-S — **must be flattened**

EfficientAD's ImageNette regularizer is mandatory for this runner. Anomalib builds a plain
`ImageFolder(imagenet_dir)`, so it expects class directories **directly** under the root.

```bash
cd /tmp
wget -q https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz
tar -xzf imagenette2.tgz
mkdir -p /content/drive/MyDrive/Anomaly_inspect/data/imagenette
mv imagenette2/train/* /content/drive/MyDrive/Anomaly_inspect/data/imagenette/
```

Expected result: `data/imagenette/n01440764/`, `n02102040/`, ... each holding `*.JPEG`.

> Do **not** let Anomalib auto-download into `data/imagenette`. Its `download_and_extract`
> leaves the archive's own `imagenette2/` folder in place, which turns the whole dataset into a
> single "class" and silently corrupts the ImageNette loss. Pre-staging with the layout above
> also skips the download (`lightning_model.py`: `if not self.imagenet_dir.is_dir()`).

Use the **train** split only; ImageNette `val/` is not needed.

### 2.4 Persist the CLIP weight cache (optional, saves ~800 MB per session)

```bash
mkdir -p /content/drive/MyDrive/Anomaly_inspect/.cache/clip
ln -sfn /content/drive/MyDrive/Anomaly_inspect/.cache/clip ~/.cache/clip
```

WinCLIP pulls `ViT-B-16-plus-240` / `laion400m_e31` on first use. Without this, every fresh
session re-downloads it.

### 2.5 One-shot staging cell (VisA + ImageNette)

Only MVTec needs a form. The other two are direct links (verified 2026-11-29). Download and
extract on Colab's fast local disk, then copy the result to Drive — extracting straight onto the
Drive mount is much slower.

```python
# Colab cell: download to /content, extract there into dedicated dirs, then copy into Drive.
%cd /content
!wget -q -c -O visa.tar https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar
!mkdir -p /content/visa_stage && tar -xf visa.tar -C /content/visa_stage
!wget -q -c -O imagenette2.tgz https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz
!tar -xzf imagenette2.tgz

DRIVE = "/content/drive/MyDrive/Anomaly_inspect/data"
!mkdir -p {DRIVE}/visa {DRIVE}/imagenette
!cp -r /content/visa_stage/* {DRIVE}/visa/
!cp -r /content/imagenette2/train/* {DRIVE}/imagenette/
!du -sh {DRIVE}/visa {DRIVE}/imagenette
```

If the session drops mid-copy, re-run the `cp` lines; they overwrite in place.

---

## 3. Start the session

```python
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/Hassan092-prog/Anomaly_inspect.git /content/Anomaly_inspect
%cd /content/Anomaly_inspect
!git checkout main && git pull --ff-only
```

```python
from notebooks.colab_setup import (
    check_runtime,
    install_pinned_research_deps,
    mount_drive_and_link_dirs,
    verify_anomalib_setup,
)

check_runtime()               # nvidia-smi: expect T4/L4
mount_drive_and_link_dirs()   # symlinks data/, artifacts/, runs/, results/ -> Drive
install_pinned_research_deps()
verify_anomalib_setup()       # expect cuda_available=True, anomalib=2.7.1
```

Notes:

- `mount_drive_and_link_dirs` preserves the tracked `results/.gitkeep` and `results/results.csv`
  by moving them onto Drive before replacing the directory with a symlink. That move is
  cross-filesystem (Drive is a separate mount), so it uses `shutil.move` (instead of `Path.replace`,
  which would raise `OSError: [Errno 18] Invalid cross-device link`).
- If `pip` changes `numpy`/`torch` under an already-imported module, restart the runtime and
  re-run only `mount_drive_and_link_dirs()` (the clone and symlinks survive a restart).
- Python 3.11 is the pinned target; `requirements-research.txt` is compiled for it.

---

## 4. Pre-flight (no GPU work, ~2 minutes)

```bash
!bash scripts/colab_sprint3_sweep.sh --dataset mvtec --no-install --dry-run
```

This verifies every category directory through the real loader, regenerates deterministic
splits (`val_fraction=0.15`, `val_seed=0`, `k∈{1,5,10}`, `seeds∈{0,1,2}`), and prints the
planned/skipped job counts. Expected: `total=45 skipped=1 pending=44`.

Repeat with `--dataset visa` for the VisA half (expected `total=36 skipped=0`).

If this step fails, fix staging — the GPU run will fail the same way, only slower.

---

## 5. Run the sweep

Run one model at a time. Each invocation resumes from `results/results.csv`, so an interrupted
session only costs the in-flight job.

```bash
# Phase 1 — fastest, validates the whole harness
!bash scripts/colab_sprint3_sweep.sh --dataset mvtec --models patchcore --no-install

# Phase 2 — the long one
!bash scripts/colab_sprint3_sweep.sh --dataset mvtec --models efficientad_s --no-install

# Phase 3
!bash scripts/colab_sprint3_sweep.sh --dataset mvtec --models winclip --no-install

# Phase 4 — VisA (only if the DoD needs it and time allows)
!bash scripts/colab_sprint3_sweep.sh --dataset visa --no-install
```

For a session that may disconnect, launch detached and tail the log:

```bash
!mkdir -p runs/logs
!nohup bash scripts/colab_sprint3_sweep.sh --dataset mvtec --models efficientad_s --no-install \
   > runs/logs/nohup_efficientad.log 2>&1 &
!tail -n 40 runs/logs/nohup_efficientad.log
```

Per-invocation logs land in `runs/logs/sprint3_<dataset>_<utc>.log` (on Drive).

### Time expectations

These are **estimates, not measurements** — record the real elapsed time from the sweep summary
line and the per-run `train_time_s` in each artifact's `meta.json`.

| Model | Dominant cost | Rough wall clock (T4/L4) |
|---|---|---|
| PatchCore | feature extraction + greedy coreset per category | ~30-60 min for 15 categories |
| EfficientAD-S | 2000 training steps × 15 categories | ~4-6 h |
| WinCLIP | CLIP forward passes over val + test | ~1.5-2.5 h |

Budget two sessions. Colab free sessions cap around 12 h and drop on idle; Pro background
execution or Kaggle (30 h/week) is safer for the EfficientAD phase.

### Useful flags

- `--max-jobs N` — cap work per invocation (useful before a known disconnect).
- `--no-profile` — skips the 10+100 profiling pass. **Do not use for the recorded run**;
  `docs/05_EVALUATION_PROTOCOL.md` §3.9 requires the profile rows. Only use it for a quick
  smoke test.
- `--dataset all` — MVTec then VisA in one invocation.

---

## 6. Verify the run

```bash
!python -m research.analysis.report
!tail -n 5 results/tables/summary.md
```

Checklist:

1. **Row count.** Before: 2 rows (`patchcore/mvtec/bottle` eval + Sprint 2 profile row). After the MVTec sweep: **`2 + 44 = 46` rows** (`1` combined metrics + profile row per executed job; **`82` rows** once all `36` VisA jobs finish). Confirm with
   `python -c "import csv;print(sum(1 for _ in open('results/results.csv'))-1)"`.
2. **Sweep summary.** The final line reads `total=45 skipped=1 ... failed=0`. Any
   `[sweep:ERROR]` lines on stderr mean that condition is missing and will be retried on rerun.
3. **Clean-only.** No row may have `shift != none` — the baseline configs declare no shifts.
4. **Coverage.** `results/tables/per_category.csv` lists 15 MVTec categories × 3 models.
5. **Sanity of magnitudes.** Image AUROC should be high (>0.9) for PatchCore/EfficientAD and
   plausibly lower for zero-shot WinCLIP. A row with AUROC near 0.5 or exactly 1.0 across all
   categories is a bug signal, not a result.
6. **Provenance.** Each artifact directory has `meta.json` with `git_sha`, `config_hash`, seed,
   `k_shot`, and the pinned environment list.
7. **Report is CSV-only.** Re-running `make report` on `homehp` after pulling `results/results.csv`
   must produce the same tables (no GPU needed).

Only then copy the numbers into `README.md`, `docs/07_ROADMAP.md`, and the retro — and only the
numbers actually present in `results/results.csv`. Everything else stays `TBD`.

---

## 7. Close Sprint 3

1. **Reproduction deltas (`T-011`/`T-012` DoD).** For 5 MVTec categories, compare this run's
   image AUROC / pixel AUROC / AUPRO against the reference values from the original papers.
   Put them in a table with a `source` column citing the paper/section. Reference values must be
   transcribed from the papers, never from memory; leave `TBD` until transcribed.
2. **Update statuses** in `docs/08_AGENT_TASKS.md`: `T-011` and `T-012` → `DONE` once a real
   category produces all metrics and the training time is recorded.
3. **Update `docs/07_ROADMAP.md`** Sprint 3 DoD checkboxes and the progress note.
4. **Write `docs/retros/sprint_3.md`** (template below).
5. **Update `README.md`** results table from the regenerated `results/tables/summary.md`.
6. **Run `make lint && make test`** on `homehp` and paste the real output in the review.

### Retro template

```markdown
# Sprint 3 Retrospective

- **What went well:**
  - Completed `4/4` planned tasks (`T-011`, `T-012`, `T-013`, `T-016`).
  - <which categories reproduced, with real numbers from results/results.csv>
- **What didn't go well:**
  - <actual failures, retries, and time sinks from the sweep logs>
- **Action items for Sprint 4:**
  - <carry-over, e.g. VisA categories still missing>
- **Velocity:** 4/4 tasks completed
```

---

## 8. Known pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| `OSError: [Errno 18] Invalid cross-device link` during setup | Drive is a separate mount; old `Path.replace` in `colab_setup.py` | Ensure `notebooks/colab_setup.py` uses `shutil.move` (merged on `main`) |
| EfficientAD loss looks wrong / ImageFolder finds 1 class | Anomalib auto-download left `imagenette2/` nested | Pre-stage flattened `data/imagenette/<wnid>/`, per §2.3 |
| `Existing split ... differs from config` | Splits were generated with a different `val_fraction`/`val_seed` | Delete `data/splits/` and let the sweep regenerate; never change the config values |
| WinCLIP prompts say `pcb1` | `class_name` defaults to the category name | Optional `class_names:` map in the sweep YAML; leave unset for a uniform comparison |
| Every job re-downloads CLIP weights | `~/.cache/clip` is not persisted | Symlink it to Drive, per §2.4 |
| Sweep re-runs finished jobs | `results/results.csv` was not persisted or `--force` was passed | Keep `results/` on Drive; drop `--force` |
| Very slow job startup | Artifacts and runs are written to Drive | Accept for the recorded run; do not silently move artifacts off Drive |
| `git status` shows deleted `results/` files | `results/` is now a symlink into Drive | Expected on Colab; do not commit from the Colab checkout |
| `RuntimeWarning: 'research.data.datasets' found in sys.modules` | `research/data/__init__.py` imports the module before `-m` re-executes it | Harmless; the counts printed after it are correct |

### Guard for Sprint 4

`sweep.py` accepts a `shifts:` list in the sweep spec and writes `shift`/`severity` into rows, but
no runner applies a corruption until `T-020`/`T-021`. Until then, a shifted sweep would record
clean-image metrics labelled as corrupted. Keep `shifts:` out of every sweep config, and add a
hard rejection in `T-020` before any shifted run is attempted.
