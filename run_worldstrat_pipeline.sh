#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MANIFEST_PATH="${MANIFEST_PATH:-data/worldstrat_manifest.csv}"
ARCHIVE_ZIP="${ARCHIVE_ZIP:-}"
ROOT_DIR="${ROOT_DIR:-}"
HR_SUFFIX="${HR_SUFFIX:-_ps.tiff}"

RUN_PREPARE=1
RUN_CACHE=1
RUN_DIFFUSION=1
RUN_ADAPTER=1
RUN_EVAL_WORLDSTRAT=1
RUN_EVAL_OPENSR_TEST=1
RUN_EVAL_DOWNSTREAM=1

TMP_CFG_DIR=""
DIFFUSION_CFG="config/train_diffusion_worldstrat.yaml"
ADAPTER_CFG="config/train_adapter_worldstrat.yaml"
EVAL_WORLDSTRAT_CFG="config/eval_worldstrat.yaml"

usage() {
  cat <<'EOF'
Usage:
  ./run_worldstrat_pipeline.sh [options]

Options:
  --archive-zip PATH         WorldStrat archive.zip path
  --root-dir PATH            Extracted WorldStrat root path
  --manifest PATH            Manifest CSV path (default: data/worldstrat_manifest.csv)
  --hr-suffix NAME           HR product suffix (default: _ps.tiff)
  --python BIN               Python executable (default: python3 or $PYTHON_BIN)

  --skip-prepare             Skip manifest generation
  --skip-cache               Skip SR_base cache generation
  --skip-diffusion           Skip diffusion LoRA training
  --skip-adapter             Skip adapter training
  --skip-eval-worldstrat     Skip held-out WorldStrat evaluation
  --skip-eval-opensr-test    Skip opensr-test evaluation
  --skip-downstream          Skip downstream evaluation

  --prepare-only             Run only manifest generation
  --train-only               Run training + cache + adapter only
  --eval-only                Run evaluations only
  --help                     Show this help

Examples:
  ./run_worldstrat_pipeline.sh --archive-zip "/mnt/c/Users/bayac/Downloads/archive.zip"
  ./run_worldstrat_pipeline.sh --root-dir "/mnt/d/worldstrat" --skip-prepare
  ./run_worldstrat_pipeline.sh --skip-prepare --eval-only
EOF
}

log() {
  printf '\n[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "Missing file: $path" >&2
    exit 1
  fi
}

require_python_module() {
  local module="$1"
  "$PYTHON_BIN" -c "import ${module}" >/dev/null 2>&1 || {
    echo "Python module '${module}' is not available in $PYTHON_BIN." >&2
    exit 1
  }
}

cleanup() {
  if [[ -n "$TMP_CFG_DIR" && -d "$TMP_CFG_DIR" ]]; then
    rm -rf "$TMP_CFG_DIR"
  fi
}

trap cleanup EXIT

while [[ $# -gt 0 ]]; do
  case "$1" in
    --archive-zip)
      ARCHIVE_ZIP="$2"
      shift 2
      ;;
    --root-dir)
      ROOT_DIR="$2"
      shift 2
      ;;
    --manifest)
      MANIFEST_PATH="$2"
      shift 2
      ;;
    --hr-suffix)
      HR_SUFFIX="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --skip-prepare)
      RUN_PREPARE=0
      shift
      ;;
    --skip-cache)
      RUN_CACHE=0
      shift
      ;;
    --skip-diffusion)
      RUN_DIFFUSION=0
      shift
      ;;
    --skip-adapter)
      RUN_ADAPTER=0
      shift
      ;;
    --skip-eval-worldstrat)
      RUN_EVAL_WORLDSTRAT=0
      shift
      ;;
    --skip-eval-opensr-test)
      RUN_EVAL_OPENSR_TEST=0
      shift
      ;;
    --skip-downstream)
      RUN_EVAL_DOWNSTREAM=0
      shift
      ;;
    --prepare-only)
      RUN_CACHE=0
      RUN_DIFFUSION=0
      RUN_ADAPTER=0
      RUN_EVAL_WORLDSTRAT=0
      RUN_EVAL_OPENSR_TEST=0
      RUN_EVAL_DOWNSTREAM=0
      shift
      ;;
    --train-only)
      RUN_EVAL_WORLDSTRAT=0
      RUN_EVAL_OPENSR_TEST=0
      RUN_EVAL_DOWNSTREAM=0
      shift
      ;;
    --eval-only)
      RUN_PREPARE=0
      RUN_CACHE=0
      RUN_DIFFUSION=0
      RUN_ADAPTER=0
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
  echo "Python executable not found: $PYTHON_BIN" >&2
  exit 1
}

require_python_module omegaconf

if [[ "$RUN_CACHE" -eq 1 || "$RUN_DIFFUSION" -eq 1 || "$RUN_ADAPTER" -eq 1 || "$RUN_EVAL_WORLDSTRAT" -eq 1 || "$RUN_EVAL_OPENSR_TEST" -eq 1 || "$RUN_EVAL_DOWNSTREAM" -eq 1 ]]; then
  require_python_module torch
  require_python_module requests
  require_python_module rasterio
  require_python_module tqdm
  require_python_module opensr_model
fi

if [[ "$RUN_EVAL_OPENSR_TEST" -eq 1 || "$RUN_EVAL_DOWNSTREAM" -eq 1 ]]; then
  require_python_module opensr_test
fi

if [[ "$RUN_PREPARE" -eq 1 ]]; then
  if [[ -n "$ARCHIVE_ZIP" && -n "$ROOT_DIR" ]]; then
    echo "Use only one of --archive-zip or --root-dir." >&2
    exit 1
  fi
  if [[ -z "$ARCHIVE_ZIP" && -z "$ROOT_DIR" ]]; then
    echo "Manifest generation needs --archive-zip or --root-dir." >&2
    exit 1
  fi
fi

mkdir -p data cache runs

if [[ "$RUN_PREPARE" -eq 1 ]]; then
  log "Preparing WorldStrat manifest"
  if [[ -n "$ARCHIVE_ZIP" ]]; then
    require_file "$ARCHIVE_ZIP"
    "$PYTHON_BIN" tools/prepare_worldstrat.py \
      --archive_zip "$ARCHIVE_ZIP" \
      --hr_suffix "$HR_SUFFIX" \
      --out "$MANIFEST_PATH"
  else
    if [[ ! -d "$ROOT_DIR" ]]; then
      echo "Missing directory: $ROOT_DIR" >&2
      exit 1
    fi
    "$PYTHON_BIN" tools/prepare_worldstrat.py \
      --root_dir "$ROOT_DIR" \
      --hr_suffix "$HR_SUFFIX" \
      --out "$MANIFEST_PATH"
  fi
fi

require_file "$MANIFEST_PATH"

if [[ "$RUN_DIFFUSION" -eq 1 || "$RUN_ADAPTER" -eq 1 || "$RUN_EVAL_WORLDSTRAT" -eq 1 ]]; then
  TMP_CFG_DIR="$(mktemp -d)"
  export MANIFEST_PATH TMP_CFG_DIR

  "$PYTHON_BIN" - <<'PY'
import os
from omegaconf import OmegaConf

manifest_path = os.environ["MANIFEST_PATH"]
tmp_dir = os.environ["TMP_CFG_DIR"]

for src_name, dst_name in [
    ("config/train_diffusion_worldstrat.yaml", "train_diffusion_worldstrat.yaml"),
    ("config/train_adapter_worldstrat.yaml", "train_adapter_worldstrat.yaml"),
    ("config/eval_worldstrat.yaml", "eval_worldstrat.yaml"),
]:
    cfg = OmegaConf.load(src_name)
    cfg.data.manifest_path = manifest_path
    OmegaConf.save(cfg, os.path.join(tmp_dir, dst_name))
PY

  DIFFUSION_CFG="$TMP_CFG_DIR/train_diffusion_worldstrat.yaml"
  ADAPTER_CFG="$TMP_CFG_DIR/train_adapter_worldstrat.yaml"
  EVAL_WORLDSTRAT_CFG="$TMP_CFG_DIR/eval_worldstrat.yaml"
fi

if [[ "$RUN_DIFFUSION" -eq 1 ]]; then
  log "Training diffusion LoRA on WorldStrat"
  "$PYTHON_BIN" train_diffusion.py --config "$DIFFUSION_CFG"
fi

if [[ "$RUN_CACHE" -eq 1 ]]; then
  log "Caching SR_base on WorldStrat"
  CACHE_ARGS=(
    tools/cache_sr_base.py
    --out cache/worldstrat_srbase_steps20
    --data_type worldstrat_manifest
    --manifest_path "$MANIFEST_PATH"
    --hr_crop 256
    --scale 4
    --normalize_lr 1.0
    --normalize_hr 10000.0
    --lr_band_order 3,2,1,7
    --hr_band_order 0,1,2,3
    --steps 20
    --batch_size 1
  )

  if [[ -f runs/diffusion_lora_worldstrat/lora_best.pt ]]; then
    CACHE_ARGS+=(--lora_path runs/diffusion_lora_worldstrat/lora_best.pt --lora_rank 16 --lora_alpha 1.0)
  else
    log "No LoRA weights found; caching the pretrained diffusion baseline."
  fi

  "$PYTHON_BIN" "${CACHE_ARGS[@]}"
fi

if [[ "$RUN_ADAPTER" -eq 1 ]]; then
  log "Training AdapterNetV2 on WorldStrat"
  "$PYTHON_BIN" train_adapter.py --config "$ADAPTER_CFG"
fi

if [[ "$RUN_EVAL_WORLDSTRAT" -eq 1 ]]; then
  log "Evaluating held-out WorldStrat split"
  "$PYTHON_BIN" tools/eval_manifest.py --config "$EVAL_WORLDSTRAT_CFG"
fi

if [[ "$RUN_EVAL_OPENSR_TEST" -eq 1 ]]; then
  log "Evaluating on opensr-test"
  "$PYTHON_BIN" eval_opensr_test.py --config config/eval_opensr_test_v2.yaml
fi

if [[ "$RUN_EVAL_DOWNSTREAM" -eq 1 ]]; then
  log "Running downstream evaluation"
  "$PYTHON_BIN" tools/eval_downstream.py \
    --config config/eval_opensr_test_v2.yaml \
    --out runs/eval_downstream_v2
fi

log "Pipeline completed"
