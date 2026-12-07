# Résultats U-Net, contribution S

## Fichiers

- `results_test.csv` contient les scores et mesures de forme des versions `V0_otsu_L` et `UNet_ResNet34_MC`, calculés sur les mêmes 60 images de test (120 lignes).
- `training_history.csv` contient l’historique des 10 époques consignées.
- `../../models/unet_resnet34_best.pth` contient le checkpoint conservé selon le meilleur Dice de validation.

Les fichiers S sont séparés de `../results.csv`, qui rassemble les résultats des variantes du pipeline classique.

## Résumé de l’évaluation

| Mesure, moyenne par image | V0 Otsu | U-Net ResNet-34 | Écart moyen apparié |
| --- | ---: | ---: | ---: |
| Dice | 0,5844 | 0,7585 | +0,1741 |
| IoU | 0,4587 | 0,6426 | +0,1839 |

Le Dice de l’U-Net est supérieur sur 48 images et inférieur sur 12. L’IC bootstrap bilatéral à 95 % de l’écart apparié est [0,1171; 0,2327] pour le Dice et [0,1221; 0,2453] pour l’IoU (10 000 tirages, graine 42). Le test de Wilcoxon apparié bilatéral donne `p < 0,001` pour les deux métriques.

La surface moyenne prédite par l’U-Net est de 19 526,8 pixels, contre 16 173,5 pixels pour la référence, soit +20,7 % sur le rapport des moyennes. L’incertitude MC moyenne est de 0,0294 sur les pixels erronés et de 0,0179 sur les pixels corrects. Cette dispersion n’est pas une probabilité calibrée.

## Historique et portée

Le meilleur Dice de validation est 0,7651 à l’époque 3. Le Dice de validation à l’époque 10 est 0,7234, tandis que la perte de validation atteint son minimum à l’époque 10 (0,7586).

L’évaluation porte sur 60 images issues du split du projet et un seul entraînement avec la graine 42. Elle ne mesure pas la variabilité entre entraînements et ne remplace pas une validation externe. Les mesures de forme restent en pixels.
