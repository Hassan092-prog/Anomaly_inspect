#!/usr/bin/env bash
# Sprint 3 baseline sweep driver for Google Colab / Kaggle GPU sessions.
#
# Runs the resumable sweep for the checked-in baseline configs:
#   mvtec -> research/configs/sweep_mvtec_baselines.yaml  (3 models x 15 categories)
#   visa  -> research/configs/sweep_visa_baselines.yaml   (3 models x 12 categories)
#
# Usage:
#   bash scripts/colab_sprint3_sweep.sh --dataset mvtec
#   bash scripts/colab_sprint3_sweep.sh --dataset visa --models winclip
#   bash scripts/colab_sprint3_sweep.sh --dataset all --max-jobs 5 --dry-run
#
# The sweep is resumable: rerunning the same command skips every condition that
# already has a row in results/results.csv, so a dropped Colab session only
# costs the job that was in flight.
set -euo pipefail

PYTHON="${PYTHON:-}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DATASETS="mvtec"
MODELS="patchcore,efficientad_s,winclip"
CATEGORIES=""
MAX_JOBS=""
DRY_RUN=0
INSTALL=1
PROFILE=1

log() { printf '[sprint3] %s\n' "$*"; }
die() {
  printf '[sprint3][ERROR] %s\n' "$*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Sprint 3 baseline sweep driver for Google Colab / Kaggle GPU sessions.

  bash scripts/colab_sprint3_sweep.sh [options]

Options:
  --dataset mvtec|visa|all   Dataset(s) to sweep (default: mvtec)
  --models a,b,c             Comma-separated models (default: patchcore,efficientad_s,winclip)
  --categories a,b,c|all     Comma-separated categories (default: all in the config)
  --max-jobs N               Run at most N unfinished jobs this invocation
  --dry-run                  Verify datasets and print planned jobs, execute nothing
  --no-install               Skip pip install (deps already present)
  --no-profile               Skip the 10+100 latency/memory profiling pass
  -h, --help                 Show this help

Rerunning the same command resumes: completed conditions are skipped via
results/results.csv. See docs/COLAB_SPRINT3_RUNBOOK.md for staging and closeout.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset)
      DATASETS="${2:?--dataset needs mvtec, visa, or all}"
      shift 2
      ;;
    --models)
      MODELS="${2:?--models needs a comma-separated list}"
      shift 2
      ;;
    --categories)
      CATEGORIES="${2:?--categories needs a comma-separated list or all}"
      shift 2
      ;;
    --max-jobs)
      MAX_JOBS="${2:?--max-jobs needs an integer}"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --no-install)
      INSTALL=0
      shift
      ;;
    --no-profile)
      PROFILE=0
      shift
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      die "Unknown argument: $1 (try --help)"
      ;;
  esac
done

case "$DATASETS" in
  mvtec | visa | all) ;;
  *) die "--dataset must be mvtec, visa, or all (got: $DATASETS)" ;;
esac

IFS=',' read -r -a MODEL_LIST <<<"$MODELS"
[[ ${#MODEL_LIST[@]} -gt 0 ]] || die "--models must not be empty"

CAT_LIST=()
if [[ -n "$CATEGORIES" && "$CATEGORIES" != "all" ]]; then
  IFS=',' read -r -a CAT_LIST <<<"$CATEGORIES"
  [[ ${#CAT_LIST[@]} -gt 0 ]] || die "--categories must not be empty"
fi

config_for() {
  case "$1" in
    mvtec) printf 'research/configs/sweep_mvtec_baselines.yaml' ;;
    visa) printf 'research/configs/sweep_visa_baselines.yaml' ;;
    *) die "Unsupported dataset: $1" ;;
  esac
}

root_for() {
  case "$1" in
    mvtec) printf 'data/mvtec_ad' ;;
    visa) printf 'data/visa' ;;
    *) die "Unsupported dataset: $1" ;;
  esac
}

check_runtime() {
  local py_version
  py_version="$("$PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  log "Python ${py_version} (pinned requirements target 3.11)"
  if [[ "$py_version" != "3.11" ]]; then
    log "WARNING: requirements-research.txt is pinned for Python 3.11; wheel resolution may differ."
  fi

  if [[ "$DRY_RUN" == 1 ]]; then
    log "Dry run: skipping GPU check."
    return
  fi

  command -v nvidia-smi >/dev/null 2>&1 ||
    die "nvidia-smi not found. Use a GPU runtime (Colab T4/L4) or pass --dry-run."
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader ||
    die "nvidia-smi failed; the GPU runtime is not healthy."
}

install_deps() {
  log "Installing pinned research dependencies (CUDA build)..."
  "$PYTHON" -m pip install --quiet -r requirements-research.txt
  "$PYTHON" -m pip install --quiet -e . --no-deps
  "$PYTHON" -c 'import anomalib, torch; print(f"[sprint3] anomalib={anomalib.__version__} torch={torch.__version__} cuda={torch.cuda.is_available()}")'
}

check_dataset() {
  local ds="$1" root out n
  root="$(root_for "$ds")"
  [[ -d "$root" ]] ||
    die "Dataset root '$root' is missing. Stage it per docs/COLAB_SPRINT3_RUNBOOK.md section 2."

  log "Verifying $ds discovery under $root ..."
  if [[ ${#CAT_LIST[@]} -gt 0 ]]; then
    local cat
    for cat in "${CAT_LIST[@]}"; do
      if ! out="$("$PYTHON" -m research.data.datasets --dataset "$ds" --root "$root" --category "$cat" 2>&1)"; then
        printf '%s\n' "$out" >&2
        die "Dataset verification failed for $ds/$cat. Fix the staging before running the sweep."
      fi
      printf '%s\n' "$out"
    done
    log "Verified ${#CAT_LIST[@]} ${ds} categories."
    return
  fi

  if ! out="$("$PYTHON" -m research.data.datasets --dataset "$ds" --root "$root" 2>&1)"; then
    printf '%s\n' "$out" >&2
    die "Dataset verification failed for $ds. Fix the staging before running the sweep."
  fi
  printf '%s\n' "$out"
  n="$(printf '%s\n' "$out" | grep -c "^${ds}/")"
  log "Verified ${n} ${ds} categories."
}

generate_splits() {
  local ds="$1" cat cats_to_build=()
  log "Checking deterministic splits (val 0.15/seed 0, k in {1,5,10} x seeds {0,1,2}) for $ds ..."
  if [[ ${#CAT_LIST[@]} -gt 0 ]]; then
    for cat in "${CAT_LIST[@]}"; do
      if [[ ! -f "data/splits/${ds}/${cat}/val_split.json" || ! -f "data/splits/${ds}/${cat}/k10_seed2.json" ]]; then
        "$PYTHON" -m research.data.make_splits --dataset "$ds" --category "$cat"
      fi
    done
  else
    mapfile -t cats_to_build < <("$PYTHON" -c "from research.data.datasets import DATASET_CATEGORIES; print('\n'.join(DATASET_CATEGORIES['${ds}']))")
    for cat in "${cats_to_build[@]}"; do
      if [[ ! -f "data/splits/${ds}/${cat}/val_split.json" || ! -f "data/splits/${ds}/${cat}/k10_seed2.json" ]]; then
        "$PYTHON" -m research.data.make_splits --dataset "$ds" --category "$cat"
      fi
    done
  fi
}

run_one_dataset() {
  local ds="$1" cfg log_path
  cfg="$(config_for "$ds")"
  [[ -f "$cfg" ]] || die "Sweep config '$cfg' not found."

  check_dataset "$ds"
  generate_splits "$ds"

  local cat_args=()
  if [[ ${#CAT_LIST[@]} -gt 0 ]]; then
    cat_args=(--categories "${CAT_LIST[@]}")
  fi

  log "Planned jobs for $ds ($cfg):"
  "$PYTHON" -m research.benchmarks.sweep \
    --sweep-config "$cfg" \
    --models "${MODEL_LIST[@]}" \
    ${cat_args[@]+"${cat_args[@]}"} \
    --device cuda \
    --dry-run

  if [[ "$DRY_RUN" == 1 ]]; then
    log "Dry run requested; not executing $ds."
    return
  fi

  mkdir -p runs/logs
  log_path="runs/logs/sprint3_${ds}_$(date -u +%Y%m%dT%H%M%SZ).log"
  log "Executing $ds sweep; full log at $log_path"

  local args=(--sweep-config "$cfg" --models "${MODEL_LIST[@]}" ${cat_args[@]+"${cat_args[@]}"} --device cuda)
  if [[ -n "$MAX_JOBS" ]]; then
    args+=(--max-jobs "$MAX_JOBS")
  fi
  if [[ "$PROFILE" == 0 ]]; then
    args+=(--no-profile)
  fi

  if ! "$PYTHON" -m research.benchmarks.sweep "${args[@]}" 2>&1 | tee -a "$log_path"; then
    die "Sweep for $ds failed. Rerun the same command to resume; see $log_path."
  fi
}

cd "$REPO_DIR"
if [[ -z "$PYTHON" ]]; then
  if [[ -x .venv/bin/python ]]; then
    PYTHON=.venv/bin/python
  else
    PYTHON=python
  fi
fi
log "Repo: $REPO_DIR (branch: $(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo 'unknown'))"
log "Python interpreter: $PYTHON"
check_runtime
if [[ "$INSTALL" == 1 ]]; then
  install_deps
fi

if [[ "$DATASETS" == "all" ]]; then
  for ds in mvtec visa; do
    run_one_dataset "$ds"
  done
else
  run_one_dataset "$DATASETS"
fi

if [[ "$DRY_RUN" == 0 ]]; then
  log "Regenerating tables and figures from results/results.csv ..."
  "$PYTHON" -m research.analysis.report
  rows=$(( $(wc -l <results/results.csv) - 1 ))
  log "Done. Rows now in results/results.csv: ${rows}"
  log "Review results/tables/summary.md and docs/figures/, then close Sprint 3 per docs/COLAB_SPRINT3_RUNBOOK.md section 7."
fi
