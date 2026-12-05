"""Compare une version candidate à une version de référence sur results.csv.

Usage :
    python experiments/compare.py V1 --reference V0_otsu_L
    python experiments/compare.py V1 --split test --final-test

Règle de protocole : le sous-ensemble test est refusé sauf avec --final-test.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# Permet l'import de src.metrics quand le script est lancé depuis la racine.
RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from src.metrics import _decouper_split, compare_versions  # noqa: E402


def _split_valide(valeur):
    """Valide un split simple ou regroupé (ex. « train+val »)."""
    _decouper_split(valeur)
    return valeur


def _analyser_arguments():
    """Définit et lit les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description="Compare une version candidate à une version de référence."
    )
    parser.add_argument("candidate", help="Nom de la version candidate (version b).")
    parser.add_argument(
        "--reference",
        default="V0_otsu_L",
        help="Nom de la version de référence (version a, défaut : V0_otsu_L).",
    )
    parser.add_argument(
        "--metric",
        default="dice",
        help="Métrique comparée (défaut : dice).",
    )
    parser.add_argument(
        "--split",
        default="val",
        type=_split_valide,
        help=(
            "Sous-ensemble comparé : train, val, test ou une combinaison avec '+' "
            "(ex. train+val ; défaut : val)."
        ),
    )
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="Autorise explicitement le sous-ensemble test (évaluation finale).",
    )
    parser.add_argument(
        "--csv",
        default=str(RACINE / "experiments" / "results.csv"),
        help="Chemin du CSV de résultats.",
    )
    parser.add_argument("--n-boot", type=int, default=10000, help="Nombre de tirages bootstrap.")
    parser.add_argument("--seed", type=int, default=42, help="Graine du bootstrap.")
    parser.add_argument("--alpha", type=float, default=0.05, help="Seuil de significativité.")
    return parser


def main():
    """Point d'entrée : lit le CSV, compare et affiche le résultat."""
    parser = _analyser_arguments()
    args = parser.parse_args()

    # Règle de protocole : le test n'est accessible qu'avec l'option explicite,
    # y compris lorsqu'il est combiné à d'autres sous-ensembles (ex. train+test).
    splits = _decouper_split(args.split)
    if "test" in splits and not args.final_test:
        parser.error(
            "Le sous-ensemble test est réservé à l'évaluation finale ; "
            "utilisez --final-test pour l'autoriser explicitement."
        )
    if "test" in splits and args.final_test:
        print("AVERTISSEMENT : évaluation sur le sous-ensemble test (final-test).")

    df = pd.read_csv(args.csv)

    # Vérification lisible de la présence des deux versions sur ce sous-ensemble.
    disponibles = sorted(df.loc[df["split"].isin(splits), "version"].unique())
    for role, version in (("candidate", args.candidate), ("référence", args.reference)):
        if version not in disponibles:
            print(
                f"Erreur : version {role} {version!r} absente du split {args.split!r}. "
                f"Versions disponibles : {disponibles}.",
                file=sys.stderr,
            )
            return 1

    try:
        resultat = compare_versions(
            df,
            args.reference,
            args.candidate,
            metric=args.metric,
            split=args.split,
            n_boot=args.n_boot,
            seed=args.seed,
            alpha=args.alpha,
        )
    except ValueError as erreur:
        print(f"Erreur : {erreur}", file=sys.stderr)
        return 1

    print("=== Comparaison de versions ===")
    print(f"Candidate (b) : {resultat['version_b']}")
    print(f"Référence (a) : {resultat['version_a']}")
    print(f"Métrique      : {resultat['metric']}")
    print(f"Split         : {resultat['split']} (n = {resultat['n']} images appariées)")
    print(f"Moyenne a     : {resultat['mean_a']:.4f}")
    print(f"Moyenne b     : {resultat['mean_b']:.4f}")
    print(f"Différence b-a: {resultat['mean_diff']:.4f}")
    print(
        f"IC bootstrap 95 % : [{resultat['ci_low']:.4f}, {resultat['ci_high']:.4f}]"
    )
    print(
        f"Wilcoxon apparié  : p = {resultat['p_wilcoxon']:.4g} "
        f"({'significatif' if resultat['wilcoxon_significant'] else 'non significatif'} "
        f"à alpha = {args.alpha})"
    )
    print(f"Décision      : {'CONSERVÉE' if resultat['kept'] else 'REJETÉE'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
