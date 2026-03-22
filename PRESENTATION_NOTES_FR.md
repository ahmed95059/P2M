# OpenSR Pro - Notes de presentation (FR)

## 0) Avancement actuel (WorldStrat / LoRA / mars 2026)
- Objectif recent: passer d'un run cross-sensor limite (`SEN2NAIPv2`) a un pipeline plus generalisable base sur `WorldStrat`.
- Diagnostic principal: le premier pipeline souffrait d'un probleme de normalisation et d'une mauvaise generalisation hors dataset d'entrainement.
- Correction effectuee:
  - normalisation unifiee pour `WorldStrat` (`LR` deja en reflectance `[0,1]`, `HR` normalise par `10000`)
  - integration d'un dataloader `WorldStrat` a partir d'un manifest
  - ajout d'un `AdapterNetV2`
  - ajout d'un fine-tuning `LoRA` sur le modele de diffusion OpenSR
  - ajout des scripts d'evaluation WorldStrat et downstream
- Etat actuel du pipeline:
  - fine-tuning diffusion `LoRA` termine avec succes sur `WorldStrat`
  - meilleur checkpoint obtenu a l'epoch 4
  - recache `SR_base` avec le meilleur `LoRA` en cours
  - entrainement `AdapterNetV2` final pas encore lance sur le nouveau cache
- Resultats `LoRA` actuels:
  - `val_loss` epoch 1: `0.4109`
  - `val_loss` epoch 2: `0.3761`
  - `val_loss` epoch 3: `0.3792`
  - `val_loss` epoch 4: `0.3751` <- meilleur
  - `val_loss` epoch 5: `0.3758`
- Interpretation:
  - le fine-tuning diffusion apprend reellement quelque chose sur `WorldStrat`
  - le meilleur compromis est atteint a l'epoch 4
  - la suite pertinente n'est plus d'augmenter les epochs LoRA, mais d'exploiter ce checkpoint pour le cache et l'adapter

## 0bis) Message cle a dire a l'encadrante
- Le projet a franchi le stade du prototype.
- Le pipeline a ete restructure pour viser la generalisation, pas seulement de bonnes metriques sur le dataset source.
- Le composant diffusion adapte a `WorldStrat` est deja valide.
- La derniere grosse etape en calcul est le recache, puis l'entrainement de l'adapter et l'evaluation finale.

## 1) Message principal (slide d'ouverture)
- Objectif: faire de la super-resolution x4 sur imagerie satellite RGB+NIR.
- Approche: base diffusion OpenSR + un Adapter residuel leger, puis inference GeoTIFF par tuilage.
- Livrables: pipeline entrainable, evaluation quantitative, sorties visuelles et viewer web.

## 2) Ce qui a ete developpe exactement
- `tools/cache_sr_base.py`: precalcul de `SR_base` (sortie diffusion) en memmap pour accelerer l'entrainement.
- `train_adapter.py`: entrainement de l'Adapter sur paires LR/HR + cache `SR_base`.
- `eval_opensr_test.py`: benchmark sur `opensr-test` (naip, spot, venus) avec metriques SR.
- `infer_geotiff.py`: inference sur GeoTIFF avec overlap blending + export option NDVI.
- `tools/generate_tiles.py`: generation de tuiles web XYZ pour visualisation cartographique.
- `webapp/index.html`: viewer Leaflet (comparaison visuelle LR/SR).

## 3) Dataset utilise (ce qu'on a fait)
- Train:
  - Source: `SEN2NAIPv2` via TACO (`sen2naipv2-crosssensor`).
  - Script: `src/opensr_pro/datasets/sen2naipv2_taco.py`.
  - Bandes: ordre force `R,G,B,NIR` (`[0,1,2,3]`).
  - Crops aligns: HR 512, LR 128, scale x4.
  - Normalisation train: LR/3000, HR/255.
  - Augmentations: flip + rotation (deterministes par index pour aligner cache).
- Test:
  - `opensr-test==1.3.3` (datasets: `naip`, `spot`, `venus`).
  - 130 samples evalues au total (62 naip, 9 spot, 59 venus), les autres exclus si nb bandes != 4.
- Inference reel:
  - Extrait Sentinel-2 LA via `tools/fetch_s2_la.py` (bbox/date/cloud filter configurables).
  - Exemple input: `data/la_s2_l2a_rgbnir.tif` (3726x2488), output x4: `outputs/la_sr_x4.tif` (14904x9952).

## 4) Modele et optimisation
- Base model: `opensr_model.SRLatentDiffusion` (config ESA OpenSR `config_10m.yaml`).
- Adapter: `src/opensr_pro/models/adapter.py`
  - Entree 8 canaux: concat(`SR_base`, `LR_up`).
  - Reseau: Conv(8->96)->GELU->Conv(96->96)->GELU->Conv(96->96)->GELU->Conv(96->4).
  - Sortie: residuel 4 canaux ajoute a `SR_base`.
- Loss train:
  - `loss = 1.0*L1 + 0.1*SAM + 0.1*ERGAS`
- Hyperparams run capture:
  - `batch_size=8`, `lr=1e-4`, `epochs=30`, early stop actif, AMP actif.
  - Run observe: arret a 16 epochs (`runs/adapter_crosssensor/`).

## 5) Convergence (a afficher en courbes)
- Courbes generees: `outputs/presentation/`
  - `curve_train_loss.svg`
  - `curve_train_components_relative.svg`
  - `curve_val_loss.svg`
  - `curve_val_psnr.svg`
  - `curve_val_ssim.svg`
  - `curve_val_sam_ergas.svg`
- Chiffres cles run actuel:
  - Train loss: `0.2342 -> 0.1516` (~ -35%).
  - Val loss: `0.1857 -> 0.1556` (best epoch 13, ~ -16%).
  - Val PSNR max: `51.68 dB` (epoch 16).
  - Val SSIM max: `0.8880`.
  - Val SAM min: `0.7148`.
  - Val ERGAS min: `0.7606`.

## 6) Resultats benchmark (opensr-test)
- Courbes/barres generees: `outputs/presentation/bar_eval_*.svg`
  - `bar_eval_psnr.svg`
  - `bar_eval_ssim.svg`
  - `bar_eval_sam.svg`
  - `bar_eval_ergas.svg`
- Resume global (moyenne 130 images):
  - Bicubic: PSNR `36.30`, SSIM `0.9198`, SAM `1.999`, ERGAS `4.795`.
  - Diffusion: PSNR `35.68`, SSIM `0.9092`, SAM `2.317`, ERGAS `5.658`.
  - Adapter: PSNR `2.48`, SSIM `0.1192`, SAM `26.60`, ERGAS `308.76`.
- Interpretation directe:
  - Sur ce run, l'Adapter degrade fortement les metriques en cross-dataset.
  - Meme constat qualitatif sur crop LA:
    - `outputs/la_crop_sr_off.tif` ~26M
    - `outputs/la_crop_sr_on.tif` ~224K
    - `outputs/la_crop_sr_on_3000.tif` ~51K
  - Ces tailles tres faibles sur outputs "adapter on" indiquent un effondrement de dynamique.

## 7) Exemples visuels a mettre dans les slides
- Exemples train (LR up / SR base / HR / Adapter):
  - `outputs/visual/sample_5652_lr_up_rgb.png`
  - `outputs/visual/sample_5652_sr_base_rgb.png`
  - `outputs/visual/sample_5652_hr_rgb.png`
  - `outputs/visual/sample_5652_adapter_rgb.png`
  - `outputs/visual/sample_6719_lr_up_rgb.png`
  - `outputs/visual/sample_6719_sr_base_rgb.png`
  - `outputs/visual/sample_6719_hr_rgb.png`
  - `outputs/visual/sample_6719_adapter_rgb.png`
- Comparaisons LR vs SR sur cas reels:
  - `outputs/rgb_test/compare_lr_sr_rgb.png`
  - `outputs/rgb_test/z1/compare_lr_sr_rgb.png`
  - `outputs/rgb_test/z2/compare_lr_sr_rgb.png`
  - `outputs/rgb_test/z3/compare_lr_sr_rgb.png`
  - `outputs/rgb_test/z4/compare_lr_sr_rgb.png`
  - `outputs/rgb_test/z5/compare_lr_sr_rgb.png`
- Vues multi-villes:
  - `outputs/us_rgb_benchmark/compare/la_compare_lr_sr_rgb.png`
  - `outputs/us_rgb_benchmark/compare/nyc_compare_lr_sr_rgb.png`
  - `outputs/us_rgb_benchmark/compare/chicago_compare_lr_sr_rgb.png`
  - `outputs/us_rgb_benchmark/compare/seattle_compare_lr_sr_rgb.png`

## 8) Trame de presentation conseillee (10 slides)
1. Probleme + objectif metier.
2. Architecture globale du pipeline.
3. Donnees et preparation (SEN2NAIPv2 + opensr-test).
4. Modeles (Diffusion + Adapter residuel).
5. Procedure d'entrainement et losses.
6. Convergence (courbes train/val).
7. Resultats quantitatifs (barres par dataset).
8. Resultats visuels (samples + villes).
9. Limites observees (adapter collapse cross-domain).
10. Feuille de route (actions correctives).

## 9) Idees pour la suite (roadmap)
- Recaler strictement les normalisations train/eval/infer (3000 vs 10000).
- Evaluer Adapter avec/without residual scaling et output clamp progressif.
- Ajouter baselines solides: bicubic, diffusion seule, UNet simple.
- Faire une etude d'ablation sur la loss (`L1`, `SAM`, `ERGAS`).
- Ajouter split geographique et saisonnier pour reduire le domain shift.
- Ajouter suivi experiment (W&B/MLflow) + courbes auto a chaque run.
- Ajouter tests de regression metriques avant export d'un checkpoint.
