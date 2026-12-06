"""Compare les versions deux à deux (mêmes images) à partir de experiments/results.csv.
Usage, depuis la racine du dépôt :
    python outils_N/compare.py                                  -> paires par défaut, sur les 300 images
    python outils_N/compare.py VERSION_A VERSION_B [trainval|train|val|test]
        -> compare deux versions sur un sous-ensemble (par défaut train+val, où l'on règle les paramètres)
Pour dice / iou : delta > 0 = amélioration. Pour les erreurs (abs_*) : delta < 0 = amélioration.
Une amélioration est « mesurable » si l'intervalle de confiance à 95 % ne contient pas 0.
Les erreurs relatives sont calculées ici : (pred - réf) / réf, à partir des colonnes pred_* et ref_* du CSV.
Les versions absentes de results.csv sont ignorées (relancer run_all.py pour les ajouter).
Sortie : experiments/comparaisons.csv"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src import config

MESURES_FORME = ("area", "perimeter", "circularity")
PAIRS = [("V2a_largest", "V2b_morpho_clean"), ("V0_otsu_L", "V2a_largest"),
         ("V0_otsu_L", "V2b_morpho_clean"), ("V0_otsu_L", "V2c_notborder"),
         ("V0_otsu_L", "V3d_valid"), ("V3d_valid", "V4_valid_notborder"),
         ("V0_otsu_L", "V4_valid_notborder"), ("V2b_morpho_clean", "V5_central"),
         ("V0_otsu_L", "V5_central")]
COLS = ["dice", "iou"] + [f"abs_{k}_err" for k in MESURES_FORME]


def compare_versions(df, a, b, col, n_boot=10000, seed=0):
    """Différence b - a sur les mêmes images : moyenne, IC95 % par bootstrap, test de Wilcoxon."""
    wide = df[df.version.isin([a, b])].pivot_table(index="image_id", columns="version", values=col)
    if a not in wide or b not in wide:
        return None
    delta = (wide[b] - wide[a]).dropna().to_numpy()
    if len(delta) == 0:
        return None
    rng = np.random.default_rng(seed)
    moyennes = rng.choice(delta, size=(n_boot, len(delta)), replace=True).mean(axis=1)
    bas, haut = np.percentile(moyennes, [2.5, 97.5])
    try:
        p = wilcoxon(delta).pvalue
    except ValueError:  # toutes les différences sont nulles
        p = float("nan")
    return {"n": len(delta), "delta_moy": delta.mean(), "ic95_bas": bas, "ic95_haut": haut, "p_wilcoxon": p}


df = pd.read_csv(config.RACINE / "experiments" / "results.csv")
for k in MESURES_FORME:
    ref = df[f"ref_{k}"].where(df[f"ref_{k}"] != 0)
    df[f"abs_{k}_err"] = ((df[f"pred_{k}"] - ref) / ref).abs()

if len(sys.argv) >= 3:
    PAIRS = [(sys.argv[1], sys.argv[2])]
    subset = sys.argv[3] if len(sys.argv) > 3 else "trainval"
    keep = ["train", "val"] if subset == "trainval" else [subset]
    df = df[df["split"].isin(keep)]
    print(f"Sous-ensemble : {subset} ({df.image_id.nunique()} images)")

presentes = set(df.version.unique())
rows = []
for a, b in PAIRS:
    if a not in presentes or b not in presentes:
        print(f"Paire ignorée (version absente de results.csv) : {a} -> {b}")
        continue
    for col in COLS:
        r = compare_versions(df.dropna(subset=[col]), a, b, col)
        if r is None:
            continue
        rows.append({"ancienne": a, "nouvelle": b, "mesure": col, "n": r["n"], "delta_moy": r["delta_moy"],
                     "IC95_bas": r["ic95_bas"], "IC95_haut": r["ic95_haut"], "p_wilcoxon": r["p_wilcoxon"]})
if not rows:
    sys.exit("Aucune paire comparable dans results.csv.")
out = pd.DataFrame(rows)
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")
print(out.to_string(index=False))
sortie = config.RACINE / "experiments" / "comparaisons.csv"
out.to_csv(sortie, index=False)
print("Fichier écrit :", sortie)
