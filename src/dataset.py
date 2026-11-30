"""Jeu de données ISIC 2018 : inventaire, split reproductible et chargement."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

# L'import relatif sert lors d'un usage en paquet, l'autre lors d'un lancement direct.
if __package__:
    from . import config
else:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import config


def list_ids():
    """Renvoie la liste triée des identifiants possédant image et masque."""
    images = {
        chemin.stem
        for chemin in config.IMAGES_DIR.rglob("*")
        if chemin.is_file() and chemin.suffix.lower() == ".jpg"
    }
    masques = set()
    for chemin in config.MASKS_DIR.rglob("*"):
        if chemin.is_file() and chemin.suffix.lower() == ".png" and chemin.stem.endswith(config.MASK_SUFFIX):
            masques.add(chemin.stem[: -len(config.MASK_SUFFIX)])

    sans_masque = sorted(images - masques)
    sans_image = sorted(masques - images)
    if sans_masque or sans_image:
        print(
            f"Attention : {len(sans_masque)} image(s) sans masque et {len(sans_image)} masque(s) sans image."
        )
        print(f"Sans masque : {sans_masque}")
        print(f"Sans image : {sans_image}")
    return sorted(images & masques)


def make_split(force=False):
    """Tire le split avec la graine du protocole et l'écrit en JSON."""
    if config.SPLIT_PATH.exists() and not force:
        print(f"Split déjà présent ({config.SPLIT_PATH}) : utiliser force=True pour le régénérer.")
        return load_split()

    identifiants = np.array(list_ids())
    if len(identifiants) < config.N_IMAGES:
        raise ValueError(
            f"Seulement {len(identifiants)} paires disponibles, {config.N_IMAGES} nécessaires."
        )

    # Le tableau trié garantit le même tirage sur toutes les machines.
    rng = np.random.default_rng(config.SEED)
    tires = rng.choice(identifiants, size=config.N_IMAGES, replace=False).tolist()

    split = {}
    debut = 0
    for nom, taille in config.SPLIT.items():
        split[nom] = tires[debut : debut + taille]
        debut += taille

    contenu = {
        "seed": config.SEED,
        "sizes": dict(config.SPLIT),
        **split,
    }
    config.SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.SPLIT_PATH.write_text(
        json.dumps(contenu, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return split


def load_split():
    """Lit split.json et vérifie effectifs, doublons et disjointeté."""
    with config.SPLIT_PATH.open(encoding="utf-8") as fichier:
        contenu = json.load(fichier)

    manquants = [nom for nom in config.SPLIT if nom not in contenu]
    if manquants:
        raise ValueError(f"Split incomplet, clés manquantes : {manquants}")
    if contenu.get("seed") != config.SEED:
        raise ValueError("La graine enregistrée ne correspond pas à config.SEED.")

    split = {nom: list(contenu[nom]) for nom in config.SPLIT}
    deja_vus = set()
    for nom, identifiants in split.items():
        if len(identifiants) != config.SPLIT[nom]:
            raise ValueError(
                f"{nom} contient {len(identifiants)} identifiants au lieu de {config.SPLIT[nom]}."
            )
        if len(set(identifiants)) != len(identifiants):
            raise ValueError(f"{nom} contient des identifiants en double.")
        chevauchements = sorted(deja_vus.intersection(identifiants))
        if chevauchements:
            raise ValueError(f"{nom} chevauche un autre sous-ensemble : {chevauchements[:5]}")
        deja_vus.update(identifiants)
    return split


def _trouver_fichier(dossier, nom):
    """Trouve un fichier à la racine du dossier ou dans un sous-dossier."""
    chemin = dossier / nom
    if chemin.is_file():
        return chemin
    for candidat in dossier.rglob(nom):
        if candidat.is_file():
            return candidat
    raise FileNotFoundError(f"Fichier introuvable : {dossier / nom}")


def load_image(ident):
    """Lit une image, convertit BGR en RGB et réduit avec INTER_AREA."""
    chemin = _trouver_fichier(config.IMAGES_DIR, f"{ident}.jpg")
    image = cv2.imread(str(chemin), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Image introuvable : {chemin}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.resize(
        image, (config.IMAGE_SIZE, config.IMAGE_SIZE), interpolation=cv2.INTER_AREA
    )


def load_mask(ident):
    """Réduit le masque en INTER_NEAREST, le binarise et garde la plus grande composante."""
    chemin = _trouver_fichier(config.MASKS_DIR, f"{ident}{config.MASK_SUFFIX}.png")
    masque = cv2.imread(str(chemin), cv2.IMREAD_GRAYSCALE)
    if masque is None:
        raise FileNotFoundError(f"Masque introuvable : {chemin}")

    # Interpolation au plus proche : aucune valeur intermédiaire dans la référence.
    masque = cv2.resize(
        masque, (config.IMAGE_SIZE, config.IMAGE_SIZE), interpolation=cv2.INTER_NEAREST
    )
    masque = masque > config.MASK_THRESHOLD

    etiquettes, nombre = ndimage.label(masque)
    if nombre == 0:
        return masque

    tailles = np.bincount(etiquettes.ravel())
    tailles[0] = 0
    plus_grande = tailles.argmax()
    return ndimage.binary_fill_holes(etiquettes == plus_grande)


def load_pair(ident):
    """Renvoie le couple (image RGB uint8, masque booléen nettoyé)."""
    return load_image(ident), load_mask(ident)


if __name__ == "__main__":
    ensemble = make_split()
    for nom, identifiants in ensemble.items():
        print(f"{nom} : {len(identifiants)} identifiants")
