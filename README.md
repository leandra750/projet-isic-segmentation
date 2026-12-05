# projet-isic-segmentation

## Objectif

Ce projet porte sur la **délimitation de lésions cutanées** dans le cadre de la **tâche 1 du jeu de données ISIC 2018**. Il fournit un outil de **mesure** de la surface et d'autres grandeurs issues des masques de segmentation.

Ce projet **n'établit aucun diagnostic médical** : il ne fait que comparer des masques prédits à des masques de référence et calculer des mesures de forme et de taille.

## Arborescence du dépôt

```text
projet-isic-segmentation/
├── data/                          # Données locales (non versionnées, sauf split.json)
│   ├── split.json                 # Split figé : 300 images, graine 42, 200/40/60
│   └── raw/
│       ├── images/                # ISIC_xxxxxxx.jpg (non versionné)
│       └── masks/                 # ISIC_xxxxxxx_segmentation.png (non versionné)
├── src/                           # Code source du pipeline
│   ├── __init__.py
│   ├── config.py                  # L
│   ├── dataset.py                 # L
│   ├── metrics.py                 # L
│   ├── pipeline.py                # L
│   ├── preprocess.py              # P
│   ├── segment.py                 # N
│   ├── postprocess.py             # N
│   ├── measures.py                # C
│   └── v0_baseline.py             # L (référence V0)
├── experiments/
│   ├── compare.py                 # L : comparaisons statistiques
│   ├── results.csv                # Sortie de run_all.py (Dice, IoU, mesures)
│   ├── analyse_formes.ipynb       # C
│   ├── validation_measures.ipynb  # C
│   ├── figures/                   # Sorties des notebooks (figures et tableaux)
│   └── masks/                     # Masques prédits (non versionnés)
├── unet/                          # S : modèles et entraînement U-Net
│   └── .gitkeep
├── run_all.py                     # L : point d'entrée du protocole
├── requirements.txt
├── README.md
└── .gitignore
```

## Prérequis

- **Python 3.13** (version testée : 3.13.9).
- Un environnement virtuel est fortement recommandé.

## Installation

Créer et activer un environnement virtuel, puis installer les dépendances :

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Sous Windows, activer l'environnement avec `.venv\Scripts\activate` plutôt que `source .venv/bin/activate`.

## Données

Les images et les masques ne sont pas fournis dans le dépôt. Placer les fichiers ainsi :

```text
data/raw/images/ISIC_xxxxxxx.jpg
data/raw/masks/ISIC_xxxxxxx_segmentation.png
```

Le jeu de données officiel est disponible ici : <https://challenge.isic-archive.com/data> (ISIC 2018, tâche 1).

Le dossier `data/` n'est pas versionné, **à l'exception de `data/split.json`**, qui est suivi par Git pour partager la répartition des images. Aucune donnée n'est téléchargée automatiquement.

> **Ne jamais régénérer `split.json` : il fixe les 300 images, la graine 42 et le split 200/40/60.**

## Reproduction

Pour exécuter toutes les versions de segmentation du pipeline :

```bash
python run_all.py
```

Cette commande produit :

- `experiments/results.csv` : une ligne par version, par sous-ensemble et par image, avec le Dice, l'IoU et les mesures de forme ;
- `experiments/masks/<version>/<image_id>.png` : les masques prédits, **non versionnés**.

## Rôles et responsabilités

| Rôle | Responsabilités | Fichiers |
| --- | --- | --- |
| L | Protocole, configuration, chargement des données, métriques, orchestration et comparaisons | `src/config.py`, `src/dataset.py`, `src/metrics.py`, `src/pipeline.py`, `src/v0_baseline.py`, `run_all.py`, `experiments/compare.py` |
| P | Prétraitement des images | `src/preprocess.py` |
| N | Segmentation et post-traitement des masques | `src/segment.py`, `src/postprocess.py` |
| C | Calcul des mesures de taille et de forme | `src/measures.py`, `experiments/analyse_formes.ipynb`, `experiments/validation_measures.ipynb` |
| S | Modèle U-Net et expérimentations associées | `unet/` |

Règle : **un fichier = un propriétaire.** Chaque fichier est modifié par une seule personne responsable.

Règle : **`src/config.py` ne se modifie qu'avec l'accord de L.**

Règle : les **paramètres sont réglés sur train/val** ; le **test n'est regardé qu'une seule fois, à la fin**.

## Citation du jeu de données

- Codella et al., *Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the International Skin Imaging Collaboration (ISIC)*, arXiv:1902.03368.
- Tschandl et al., *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions*, Scientific Data 5, 180161 (2018).
- MSK (Memorial Sloan Kettering Cancer Center), *Skin Lesion Analysis Toward Melanoma Detection: A Challenge at the 2017 International Symposium on Biomedical Imaging (ISBI), Hosted by the International Skin Imaging Collaboration (ISIC)*, arXiv:1710.05006.
- Les données de la tâche 1 ISIC 2018 sont distribuées sous licence **CC-0**.
