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
