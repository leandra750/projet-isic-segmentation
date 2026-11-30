# Ne modifier qu'avec l'accord du responsable Protocole (L)
"""Constantes figées du protocole ISIC 2018 (tâche 1)."""

from pathlib import Path

# Effectifs et tirage : figés pour garantir la reproductibilité.
N_IMAGES = 300
SEED = 42
SPLIT = {"train": 200, "val": 40, "test": 60}

# Le protocole doit répartir exactement toutes les images tirées.
if sum(SPLIT.values()) != N_IMAGES:
    raise ValueError("La somme de SPLIT doit être égale à N_IMAGES.")

# Format commun des tableaux envoyés au pipeline.
IMAGE_SIZE = 256
METRICS = ("dice", "iou")

# Chemins absolus calculés depuis ce fichier, indépendamment du dossier courant.
RACINE = Path(__file__).resolve().parent.parent
IMAGES_DIR = RACINE / "data" / "raw" / "images"
MASKS_DIR = RACINE / "data" / "raw" / "masks"
SPLIT_PATH = RACINE / "data" / "split.json"

# Convention de nommage des masques et binarisation de référence.
MASK_SUFFIX = "_segmentation"
MASK_THRESHOLD = 127
