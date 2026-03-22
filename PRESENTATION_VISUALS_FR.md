# Rendus Visuels Retenus

Objectif: garder `5` rendus visuels Sentinel-2 -> SR qui sont assez propres et
lisibles pour une soutenance, sans sur-promettre un rendu de type Gamma Earth.

## Rendu Conseille

Le mode a privilegier pour la presentation finale est:

- `app_ready` ou `app_premium` si le bruit reste contenu
- `app_wow` uniquement pour une demo plus spectaculaire

Le meilleur compromis actuel reste:

- sortie scientifique: `LoRA + AdapterV2`
- sortie visuelle: `display_refiner + app_ready/app_premium`

## Les 5 Zones Retenues

1. Paris centre monumental
   - rendu retenu: `outputs/compare_paris_final_clean/compare_lr_sr_rgb.png`
   - raison: scene riche, gain visible sur les axes, parcs et geometries urbaines

2. San Francisco urbain
   - rendu retenu: `outputs/compare_sf_display_refined/compare_lr_sr_rgb.png`
   - raison: tissu urbain regulier, gain perceptible sans etre trop artificiel

3. LA coeur urbain
   - rendu retenu: `outputs/compare_quick_app_ready/compare_lr_sr_rgb.png`
   - raison: exemple simple et lisible pour montrer le passage LR -> SR

4. LA zone colline / habitat diffus
   - rendu retenu: `outputs/zone_a/compare_lr_sr_rgb.png`
   - raison: montre un comportement sur relief et vegetation, pas seulement du bati dense

5. LA zone mixte urbain / golf / commerces
   - rendu retenu: `outputs/zone_b/compare_lr_sr_rgb.png`
   - raison: scene tres demonstrative avec structures geometriques et contrastes differencies

## Zones Ecartees

- Chicago:
  gain visible, mais rendu encore trop granuleux

- Echantillons WorldStrat pour la demo visuelle:
  utiles scientifiquement, mais souvent peu photogeniques a cause du HR pansharp/stretches

## Ordre Recommande Pour La Soutenance

1. Paris
2. LA coeur urbain
3. LA zone mixte
4. LA relief / habitat diffus
5. San Francisco

## Message A Dire

"La partie scientifique est validee sur WorldStrat. Pour la demonstration
visuelle, nous retenons des zones Sentinel-2 reelles, plus lisibles a l'oeil.
Le pipeline apporte un gain de detail et de lisibilite, meme si le rendu reste
plus conservateur qu'un produit commercial comme Gamma Earth."
