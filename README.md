# projet-isic-segmentation

## Objectif

Ce projet porte sur la délimitation de lésions cutanées dans le cadre de la tâche 1 du jeu de données ISIC 2018. Il fournit un outil de mesure de la surface et d'autres grandeurs issues des masques de segmentation. Il n'est pas destiné à établir un diagnostic médical.

## Arborescence du dépôt

```text
projet-isic-segmentation/
├── data/                  # Données locales (non versionnées, sauf split.json)
│   └── .gitkeep
├── src/                   # Code source des pipelines et de l'évaluation
│   ├── __init__.py
│   ├── config.py
│   ├── dataset.py
│   ├── measures.py
│   ├── metrics.py
│   ├── pipeline.py
│   ├── pre_process.py
│   ├── preprocess.py
│   ├── segment.py
│   ├── postprocess.py
│   ├── pretraitement1.ipynb
│   ├── unet_model.py
│   └── v0_baseline.py
├── unet/                  # Modèles et entraînement U-Net
│   └── entrainement_unet_isic_colab.ipynb
├── models/                # Checkpoints versionnés
│   └── unet_resnet34_best.pth
├── experiments/           # Résultats et expérimentations
│   ├── results.csv         # Résultats des versions du pipeline classique
│   ├── masks/              # Masques générés localement (ignorés par Git)
│   ├── analyse_*.ipynb     # Notebooks d'analyse
│   ├── figures/            # Figures des analyses
│   └── unet/               # Résultats U-Net et historique d’entraînement
├── .gitignore
├── README.md
├── requirements.txt
└── run_all.py             # Point d'entrée pour reproduire le pipeline
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Sous Windows, activer l'environnement avec `.venv\Scripts\activate` plutôt que `source .venv/bin/activate`.

## Données

Les images JPG et masques PNG ISIC 2018 doivent être placés dans `data/raw/images/` et `data/raw/masks/`. Ce dossier n'est pas versionné, à l'exception de `data/split.json`, qui est suivi par Git pour partager la répartition des images. Aucune donnée n'est téléchargée automatiquement.

## Reproduction

```bash
python run_all.py
```

Cette commande calcule les métriques et mesures de forme des versions déclarées dans `src/pipeline.py` sur les trois sous-ensembles, puis évalue le checkpoint U-Net sur le test avec dix passes de dropout Monte-Carlo. La version classique active est `V0_otsu_L`. Les résultats classiques sont écrits dans `experiments/results.csv`; les résultats appariés Otsu/U-Net restent dans `experiments/unet/results_test.csv`. Les masques prédits sont enregistrés dans `experiments/masks/`, ignoré par Git.

Pour exécuter uniquement le pipeline classique, sans PyTorch ni checkpoint U-Net :

```bash
python run_all.py --skip-unet
```

## Résultats de la contribution S

Sur 60 images de test appariées, le U-Net ResNet-34 obtient un Dice moyen de 0,759 et un IoU moyen de 0,643, contre 0,584 et 0,459 pour V0 Otsu. Son Dice est supérieur sur 48 images. Les fichiers, les intervalles de confiance appariés et les limites de lecture sont décrits dans [`experiments/unet/README.md`](experiments/unet/README.md). Le checkpoint retenu sur la validation est dans `models/unet_resnet34_best.pth`.

Les résultats S restent dans `experiments/unet/` pour ne pas mélanger cette évaluation avec `experiments/results.csv`, produit par le pipeline classique.

## Rôles et responsabilités

| Rôle | Responsabilités | Fichiers |
| --- | --- | --- |
| Leandra | Configuration, chargement des données, métriques et orchestration | `src/config.py`, `src/dataset.py`, `src/metrics.py`, `run_all.py` |
| P | Prétraitement des images | `src/preprocess.py` |
| N | Segmentation et post-traitement des masques | `src/segment.py`, `src/postprocess.py` |
| C | Calcul des mesures | `src/measures.py` |
| S | Modèle U-Net et expérimentations | `src/unet_model.py`, `unet/`, `experiments/` |

Règle : un fichier = un propriétaire. Chaque fichier est modifié par une seule personne responsable.

Règle : `src/config.py` ne se modifie qu'avec l'accord de Leandra.

## Citation du jeu de données

- Codella et al., *Skin Lesion Analysis Toward Melanoma Detection: A Challenge at the 2017 International Symposium on Biomedical Imaging (ISBI), Hosted by the International Skin Imaging Collaboration (ISIC)*, arXiv:1902.03368.
- Tschandl et al., *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions* (HAM10000).
