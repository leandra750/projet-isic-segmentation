"""Diagnostic « oracle » : le problème vient-il du SEUIL (la lésion n'est pas dans le masque d'Otsu)
ou du CHOIX DE LA ZONE (la lésion est dans le masque mais on garde une autre composante) ?

Pour chaque image : masque V2b (Otsu + ouverture/fermeture de rayon 3), découpé en composantes connexes.
 - dice_largest : Dice si on garde la plus grande composante (= règle de V2b)
 - dice_oracle  : Dice de la MEILLEURE composante (on regarde la référence : c'est une borne haute)

Usage, depuis la racine du dépôt : python outils_N/oracle.py
Sortie : experiments/oracle.csv
Contrôle : la moyenne de dice_largest doit être proche du Dice moyen de V2b_morpho_clean (≈ 0,60)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import label
from skimage.morphology import disk

from src import config
from src.dataset import make_split, load_pair
from src.v0_baseline import pre_L, seg_otsu

try:
    from tqdm import tqdm
except ImportError:  # tqdm est facultatif
    def tqdm(iterable, **kwargs):
        return iterable


def dice(pred, ref):
    """Dice entre deux masques booléens (1 si les deux sont vides)."""
    pred = np.asarray(pred, dtype=bool)
    ref = np.asarray(ref, dtype=bool)
    somme = pred.sum() + ref.sum()
    if somme == 0:
        return 1.0
    return 2.0 * np.logical_and(pred, ref).sum() / somme


def component_dices(mask, ref, radius=3):
    se = disk(radius)
    m = ndi.binary_closing(ndi.binary_opening(mask.astype(bool), se), se)
    lab = label(m)
    if lab.max() == 0:
        return [], 0.0
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    ds = [dice(ndi.binary_fill_holes(lab == k), ref) for k in range(1, lab.max() + 1)]
    return ds, ds[sizes[1:].argmax()]


def main():
    split = make_split()
    id2split = {i: s for s, ids in split.items() if isinstance(ids, list) for i in ids}
    rows = []
    for img_id in tqdm(id2split, desc="oracle"):
        img, ref = load_pair(img_id)  # la référence est déjà nettoyée par dataset.py
        ds, d_large = component_dices(seg_otsu(pre_L(img)), ref)
        rows.append({"image_id": img_id, "split": id2split[img_id], "n_composantes": len(ds),
                     "dice_largest": d_large, "dice_oracle": max(ds) if ds else 0.0})
    df = pd.DataFrame(rows)
    df["erreur_de_choix"] = (df.dice_oracle - df.dice_largest) > 0.1  # une autre composante était nettement meilleure
    df["lesion_absente"] = df.dice_oracle < 0.3                       # aucune composante ne ressemble à la lésion
    sortie = config.RACINE / "experiments" / "oracle.csv"
    df.to_csv(sortie, index=False)
    g = df.groupby("split").agg(n=("image_id", "count"), dice_largest=("dice_largest", "mean"),
                                dice_oracle=("dice_oracle", "mean"), erreurs_de_choix=("erreur_de_choix", "sum"),
                                lesions_absentes=("lesion_absente", "sum")).round(3)
    tot = df.agg({"dice_largest": "mean", "dice_oracle": "mean", "erreur_de_choix": "sum",
                  "lesion_absente": "sum"}).round(3)
    print(g.to_string())
    print(f"\nTOTAL ({len(df)} images) :")
    print(tot.to_string())
    print("Fichier écrit :", sortie)


if __name__ == "__main__":
    main()
