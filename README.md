# OpenSR Pro (RGB+NIR)

Production-minded pipeline for RGB+NIR super-resolution with OpenSR LDSR-S2 + residual Adapter.

## Quick Start

1) Install

```bash
pip install -r requirements.txt
```

2) Cache SR_base (diffusion output)

```bash
python tools/cache_sr_base.py --out cache/sen2naipv2_crosssensor_srbase_steps20
```

3) Train Adapter (x4)

```bash
python train_adapter.py --sr_cache cache/sen2naipv2_crosssensor_srbase_steps20 --out runs/adapter_crosssensor --epochs 80 --lr 1e-4 --seed 123
```

3b) Fine-tune Diffusion UNet (optional)

```bash
python train_diffusion.py --config config/train_diffusion.yaml
```

Set `model.finetune_path` in `config/eval_opensr_test*.yaml` or `config/infer_geotiff*.yaml` to use the fine-tuned weights.

4) Evaluate on opensr-test

```bash
python eval_opensr_test.py --config config/eval_opensr_test.yaml
```

5) Inference on GeoTIFF

```bash
python infer_geotiff.py --config config/infer_geotiff.yaml
```

## Notes

- The Adapter expects 4 bands in order: R, G, B, NIR.
- The caching dataset uses deterministic crops so SR_base aligns with training.
- Use `tools/inspect_dataset_ranges.py` to verify normalization values.

## Recommended WorldStrat Workflow

Build the manifest from the pansharpened HR product so the x4 target is created
from native high-resolution content instead of assuming a false integer ratio:

```bash
python3 tools/prepare_worldstrat.py --archive_zip /path/to/archive.zip --hr_suffix _ps.tiff --out data/worldstrat_manifest.csv
```

Train LoRA on WorldStrat first:

```bash
python3 train_diffusion.py --config config/train_diffusion_worldstrat.yaml
```

Then rebuild `SR_base` with the fine-tuned diffusion model, train AdapterV2, and evaluate:

```bash
python3 tools/cache_sr_base.py --out cache/worldstrat_srbase_steps20 --data_type worldstrat_manifest --manifest_path data/worldstrat_manifest.csv --hr_crop 256 --scale 4 --normalize_lr 1.0 --normalize_hr 10000.0 --lr_band_order 3,2,1,7 --hr_band_order 0,1,2,3 --steps 20 --batch_size 1 --lora_path runs/diffusion_lora_worldstrat/lora_best.pt --lora_rank 16 --lora_alpha 1.0
python3 train_adapter.py --config config/train_adapter_worldstrat.yaml
python3 tools/eval_manifest.py --config config/eval_worldstrat.yaml
python3 eval_opensr_test.py --config config/eval_opensr_test_v2.yaml
python3 tools/eval_downstream.py --config config/eval_opensr_test_v2.yaml --out runs/eval_downstream_v2
```

Or run the full pipeline with one command:

```bash
chmod +x run_worldstrat_pipeline.sh
./run_worldstrat_pipeline.sh --archive-zip "/mnt/c/Users/bayac/Downloads/archive.zip"
```

## Web App Workflow

Build a Gamma Earth-like viewer from a Sentinel-2 zone in three steps:

1. Fetch or prepare a Sentinel-2 `RGB+NIR` GeoTIFF:

```bash
python tools/fetch_s2_rgbnir.py --bbox "-118.55,33.90,-118.15,34.12" --datetime 2024-06-01/2024-09-30 --cloud_lt 3 --out data/la_s2_l2a_rgbnir.tif
```

The fetch script is generic despite the older `fetch_s2_la.py` name. You can use any Sentinel-2 zone by changing `--bbox`, for example:

```bash
python tools/fetch_s2_rgbnir.py --bbox "-87.74,41.84,-87.64,41.92" --datetime 2024-06-01/2024-09-30 --cloud_lt 3 --out data/chi_s2_rgbnir.tif
python tools/fetch_s2_rgbnir.py --bbox "2.25,48.80,2.42,48.91" --datetime 2024-06-01/2024-09-30 --cloud_lt 3 --out data/paris_s2_rgbnir.tif
```

2. Run super-resolution on the zone:

```bash
python infer_geotiff.py --config config/infer_geotiff_v2.yaml --input data/la_s2_l2a_rgbnir.tif --output outputs/la_sr_v2_x4.tif --tmp_dir cache/tiling_la
```

3. Build display-ready GeoTIFFs, web tiles, and register the zone in the app:

```bash
python tools/build_zone_products.py --zone_id la --label "US/LA" --lr data/la_s2_l2a_rgbnir.tif --sr outputs/la_sr_v2_x4.tif --vis_mode app_ready
```

Optional: train and use the learned RGB display refiner to push visual sharpness further while keeping the multispectral SR output unchanged:

```bash
python train_display_refiner.py --config config/train_display_refiner_worldstrat.yaml
python tools/build_zone_products.py --zone_id la --label "US/LA" --lr data/la_s2_l2a_rgbnir.tif --sr outputs/la_sr_v2_x4.tif --vis_mode app_wow --display_refiner_path runs/display_refiner_worldstrat/display_best.pt
```

Then serve the repo root and open the viewer:

```bash
python -m http.server 8000
```

Open:

```text
http://localhost:8000/webapp/
```

The viewer reads `webapp/zones.json` and expects tiles under `tiles/<zone>_lr` and `tiles/<zone>_sr`.

## Test Any Sentinel-2 Zone With A Visual Preset

If you want the same style of RGB output as the retained Paris renders, you can
run the full pipeline from a single Sentinel-2 `10 m` GeoTIFF:

```bash
python3 tools/run_s2_preset_rgb.py --input data/paris_s2_rgbnir.tif --zone_id paris --preset paris_premium
```

This wrapper will:

1. run `infer_geotiff.py` with the `LoRA + AdapterV2` stack if no SR GeoTIFF is provided
2. export `lr_rgb_up.png`, `sr_rgb.png`, and `compare_lr_sr_rgb.png` with the selected display preset

Outputs are written to:

```text
outputs/s2_rgb_tests/<zone_id>/
```

Examples for other zones:

```bash
python3 tools/run_s2_preset_rgb.py --input data/chi_s2_rgbnir.tif --zone_id chicago --preset paris_premium
python3 tools/run_s2_preset_rgb.py --input data/la_s2_l2a_rgbnir.tif --zone_id la --preset paris_premium
```

Available presets:

- `paris_premium`: stronger `app_premium` look with the learned `display_refiner`
- `paris_final_clean`: softer `app_ready` look for a cleaner, more conservative result

If you already have an SR GeoTIFF, you can skip inference:

```bash
python3 tools/run_s2_preset_rgb.py --input data/paris_s2_rgbnir.tif --sr outputs/paris_sr_v2_x4.tif --zone_id paris --preset paris_premium
```

## Project Layout

```
opensr-pro/
  config/
  src/opensr_pro/
  tools/
  train_adapter.py
  eval_opensr_test.py
  infer_geotiff.py
```
