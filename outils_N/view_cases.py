"""Affiche les images où une version se trompe le plus.
Usage, depuis la racine du dépôt :
    python outils_N/view_cases.py                      -> 6 pires cas de V0_otsu_L
    python outils_N/view_cases.py V5_central 8         -> 8 pires cas de V5_central
    python outils_N/view_cases.py V0_otsu_L 6 random   -> 6 cas tirés au hasard
Prérequis : experiments/results.csv produit par run_all.py pour cette version.
Sortie : experiments/cases_<version>_<mode>.png"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.dataset import load_pair
from src.pipeline import run_version

version = sys.argv[1] if len(sys.argv) > 1 else "V0_otsu_L"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
mode = sys.argv[3] if len(sys.argv) > 3 else "worst"

df = pd.read_csv(config.RACINE / "experiments" / "results.csv")
d = df[df.version == version]
if d.empty:
    sys.exit(f"Version absente de results.csv : {version}")
n = min(n, len(d))
d = d.sort_values("dice").head(n) if mode == "worst" else d.sample(n, random_state=0)

fig, axes = plt.subplots(len(d), 4, figsize=(11, 2.6 * len(d)), squeeze=False)
for r, (_, row) in enumerate(d.iterrows()):
    img, ref = load_pair(row.image_id)  # la référence est déjà nettoyée par dataset.py
    pred = run_version(version, img)
    for c, (im, t) in enumerate([(img, f"{row.image_id}"), (ref, "référence"),
                                 (pred, f"prédit (Dice {row.dice:.2f})")]):
        axes[r, c].imshow(im, cmap="gray")
        axes[r, c].set_title(t, fontsize=8)
        axes[r, c].axis("off")
    axes[r, 3].imshow(img)
    axes[r, 3].axis("off")
    axes[r, 3].set_title("rouge = réf., bleu = prédit", fontsize=8)
    axes[r, 3].contour(ref, levels=[0.5], colors="red", linewidths=1)
    axes[r, 3].contour(pred, levels=[0.5], colors="cyan", linewidths=1)
plt.tight_layout()
out = config.RACINE / "experiments" / f"cases_{version}_{mode}.png"
plt.savefig(out, dpi=110)
print("Image enregistrée :", out)
