# projet-isic-segmentation

## Objectif

Ce projet porte sur la délimitation de lésions cutanées dans le cadre de la tâche 1 du jeu de données ISIC 2018. Il fournit un outil de mesure de la surface et d'autres grandeurs issues des masques de segmentation. Il n'est pas destiné à établir un diagnostic médical.

## Arborescence du dépôt

```text
projet-isic-segmentation/
├── data/                  # Données locales (non versionnées, sauf split.json)
│   └── .gitkeep
├── src/                   # Code source du pipeline
│   ├── __init__.py
│   ├── config.py
│   ├── dataset.py
│   ├── metrics.py
│   ├── preprocess.py
│   ├── segment.py
│   ├── postprocess.py
│   ├── measures.py
│   └── pipeline.py
├── unet/                  # Modèles et entraînement U-Net
│   └── entrainement_unet_isic_colab.ipynb
├── models/                # Checkpoints versionnés
│   └── unet_resnet34_best.pth
├── experiments/           # Résultats et expérimentations
│   ├── results.csv         # Résultats des versions du pipeline classique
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

Les données ISIC 2018 doivent être placées dans `data/`. Ce dossier n'est pas versionné, à l'exception de `data/split.json`, qui est suivi par Git pour partager la répartition des images. Aucune donnée n'est téléchargée automatiquement.

## Reproduction

```bash
python run_all.py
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
| S | Modèle U-Net et expérimentations | `unet/`, `experiments/` |

Règle : un fichier = un propriétaire. Chaque fichier est modifié par une seule personne responsable.

Règle : `src/config.py` ne se modifie qu'avec l'accord de Leandra.

## Citation du jeu de données

- Codella et al., *Skin Lesion Analysis Toward Melanoma Detection: A Challenge at the 2017 International Symposium on Biomedical Imaging (ISBI), Hosted by the International Skin Imaging Collaboration (ISIC)*, arXiv:1902.03368.
- Tschandl et al., *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions* (HAM10000).
