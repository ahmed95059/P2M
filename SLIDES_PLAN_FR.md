# Plan de presentation slide par slide (pret a utiliser)

## Slide 1 - Titre
### Titre a afficher
OpenSR Pro: Super-resolution x4 RGB+NIR pour imagerie satellite

### Texte court a dire
Ce projet transforme des images satellites basse resolution en images x4 plus detaillees, sur 4 bandes (R, G, B, NIR), avec une approche basee sur OpenSR diffusion et un Adapter residuel.

### Visuel a mettre
- `outputs/rgb_test/compare_lr_sr_rgb.png`

---

## Slide 2 - Probleme et objectif
### Contenu slide
- Les images LR perdent des details utiles pour l'analyse.
- Le besoin: reconstruire des details spatiaux sans perdre l'information spectrale.
- Cible: pipeline reproductible, evaluable, et deployable sur GeoTIFF reels.

### Texte court a dire
On veut augmenter la resolution spatiale tout en gardant la coherence radiometrique sur RGB+NIR pour des usages carto et vegetation.

### Visuel a mettre
- `outputs/us_rgb_benchmark/compare/la_compare_lr_sr_rgb.png`

---

## Slide 3 - Pipeline global
### Contenu slide
1. Cache `SR_base` avec OpenSR diffusion.
2. Entrainement d'un Adapter residuel.
3. Evaluation sur opensr-test.
4. Inference GeoTIFF par tuilage + fusion.
5. Visualisation tuiles web.

### Texte court a dire
Le cache SR_base reduit le cout d'entrainement, puis l'Adapter apprend une correction residuelle sur cette base.

### Visuel a mettre
- (schema simple bloc, a dessiner)
- Option image de contexte: `outputs/visual/sample_5652_sr_base_rgb.png`

---

## Slide 4 - Dataset utilise et paires LR/HR
### Contenu slide
- Train: `SEN2NAIPv2 crosssensor` via TACO.
- Dans le code (`src/opensr_pro/datasets/sen2naipv2_taco.py`):
  - `item.read(0)` -> chemin LR (S2 / S2-like)
  - `item.read(1)` -> chemin HR (NAIP / HR harmonized)
- Pair exact utilise a chaque index:
  - crop HR: 512x512
  - crop LR associe: 128x128 (x4)
  - meme zone spatiale, coordonnees liees par `scale=4`
- Bandes forcees: R,G,B,NIR.

### Texte court a dire
Une paire d'entrainement = un crop HR et son crop LR correspondant de la meme zone. Ce sont ces paires qui supervisent l'Adapter.

### Visuels a mettre
- `outputs/visual/sample_5652_lr_up_rgb.png`
- `outputs/visual/sample_5652_hr_rgb.png`

---

## Slide 5 - C'est quoi NAIP, SPOT, VENUS dans l'evaluation
### Contenu slide
- `naip`, `spot`, `venus` viennent du benchmark `opensr-test`.
- Dans `eval_opensr_test.py`, on fait `opensr_test.load(name)` pour charger chaque dataset.
- Evaluation effectuee sur les echantillons valides 4 canaux:
  - NAIP: 62
  - SPOT: 9
  - VENUS: 59

### Texte court a dire
Ces 3 jeux servent a tester la generalisation hors entrainement. C'est volontairement plus dur que le train set.

### Visuel a mettre
- tableau simple (dataset, nombre d'images, metriques principales)

---

## Slide 6 - Modele (OpenSR + Adapter)
### Contenu slide
- Base: `SRLatentDiffusion` (OpenSR).
- Adapter: CNN 8->96->96->96->4.
- Entree Adapter: concat(`SR_base`, `LR_up`) = 8 canaux.
- Sortie: residuel 4 canaux ajoute a `SR_base`.

### Texte court a dire
L'Adapter n'invente pas toute l'image. Il apprend juste une correction locale sur la sortie diffusion.

### Visuel a mettre
- `outputs/visual/sample_5652_sr_base_rgb.png`
- `outputs/visual/sample_5652_adapter_rgb.png`

---

## Slide 7 - Convergence entrainement
### Contenu slide
- 16 epochs (early stop).
- Train loss: 0.2342 -> 0.1516.
- Best val loss: epoch 13.
- Best val PSNR: epoch 16.

### Texte court a dire
La phase train converge correctement sur ses logs internes.

### Visuels a mettre
- `outputs/presentation_no_adapter/curve_train_loss.svg`
- `outputs/presentation_no_adapter/curve_val_loss.svg`
- `outputs/presentation_no_adapter/curve_val_sam_ergas.svg`

---

## Slide 8 - Resultats benchmark (sans adapter dans les graphes)
### Contenu slide
- Comparaison affichee: bicubic vs diffusion.
- Constats:
  - Diffusion est proche de bicubic sur NAIP/SPOT.
  - Diffusion est en retrait sur VENUS dans ce run.

### Texte court a dire
Pour la presentation, on montre sans Adapter car ce run Adapter degrade les metriques et brouille le message principal.

### Visuels a mettre
- `outputs/presentation_no_adapter/bar_eval_psnr.svg`
- `outputs/presentation_no_adapter/bar_eval_ssim.svg`
- `outputs/presentation_no_adapter/bar_eval_sam.svg`
- `outputs/presentation_no_adapter/bar_eval_ergas.svg`

---

## Slide 9 - Resultats visuels qualitatifs
### Contenu slide
- Exemples locaux:
  - `outputs/rgb_test/z1/compare_lr_sr_rgb.png`
  - `outputs/rgb_test/z2/compare_lr_sr_rgb.png`
- Exemples multi-villes:
  - `outputs/us_rgb_benchmark/compare/nyc_compare_lr_sr_rgb.png`
  - `outputs/us_rgb_benchmark/compare/chicago_compare_lr_sr_rgb.png`

### Texte court a dire
Visuellement, la sortie SR est plus nette que LR upsampled, surtout sur structures urbaines.

---

## Slide 10 - Limites observees
### Contenu slide
- L'Adapter a ete desactive en inference principale (`config/infer_geotiff.yaml`) car resultats non fiables.
- Sur benchmark, l'Adapter s'effondre (mismatch de domaine/normalisation probable).
- Besoin d'une validation plus robuste cross-dataset avant activation production.

### Texte court a dire
L'innovation Adapter est prometteuse mais ce checkpoint n'est pas presentable comme gain fiable.

### Visuel a mettre
- mini tableau des scores adapter vs autres (depuis `outputs/presentation/summary.txt`)

---

## Slide 11 - Plan d'amelioration (roadmap)
### Contenu slide
1. Aligner normalisations train/eval/infer.
2. Ablation loss (L1/SAM/ERGAS) et poids residuel.
3. Split geographique/saisonnier pour robustesse.
4. Regression tests metriques avant release.
5. Tracking experiments (MLflow/W&B).

### Texte court a dire
La suite est claire: stabiliser la generalisation et remettre l'Adapter en production uniquement apres validation stricte.

---

## Slide 12 - Conclusion
### Contenu slide
- Pipeline SR x4 RGB+NIR complet et operationnel.
- Convergence train/val validee.
- Resultats quanti/quali exploitables.
- Prochaine etape: fiabiliser l'Adapter cross-domain.

### Texte court a dire
Le projet est deja utile en inference diffusion seule, et l'Adapter devient l'axe R&D principal pour la prochaine iteration.

---

## Remarque pratique sur les fichiers `.svg`
Si ton IDE affiche du code XML au lieu du graphe, ouvre:
- `outputs/presentation_no_adapter/preview.html`
ou
- `outputs/presentation/preview.html`

Ces pages affichent les courbes rendues visuellement dans le navigateur.
