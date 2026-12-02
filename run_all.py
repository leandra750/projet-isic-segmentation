"""Exécute les versions de segmentation, écrit le CSV et les masques prédits."""

import argparse
import csv
import importlib

import cv2
import numpy as np

from src import config, dataset, metrics, pipeline


CHAMPS_BASE = ["version", "split", "image_id", "dice", "iou"]
ORDRE_SPLIT = {"train": 0, "val": 1, "test": 2}


def _charger_mesures_forme():
    """Renvoie (compute_measures, noms) si le module de C le fournit, sinon (None, ())."""
    try:
        module = importlib.import_module("src.measures")
    except Exception:
        return None, ()
    fonction = getattr(module, "compute_measures", None)
    if not callable(fonction):
        return None, ()
    # La liste des noms sert à remplir des NaN si un calcul échoue sur un masque.
    noms = tuple(getattr(module, "NOMS_MESURES", ()))
    return fonction, noms


def _sauver_masque(masque, chemin):
    """Écrit un masque booléen en PNG avec les valeurs 0 et 255."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    image = masque.astype(np.uint8) * 255
    if not cv2.imwrite(str(chemin), image):
        raise OSError(f"Impossible d'écrire le masque : {chemin}")


def _lire_csv(chemin):
    """Lit les lignes existantes et leurs colonnes, sans échouer si absent."""
    if not chemin.exists():
        return [], []
    with chemin.open(newline="", encoding="utf-8") as fichier:
        lecteur = csv.DictReader(fichier)
        return list(lecteur), list(lecteur.fieldnames or [])


def _cle_tri(ligne):
    """Fournit un ordre stable pour rendre le CSV reproductible."""
    split = ligne.get("split", "")
    return (
        ligne.get("version", ""),
        ORDRE_SPLIT.get(split, len(ORDRE_SPLIT)),
        split,
        ligne.get("image_id", ""),
    )


def _ecrire_csv(chemin, lignes, champs):
    """Écrit toutes les lignes avec l'ordre de colonnes demandé."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("w", newline="", encoding="utf-8") as fichier:
        writer = csv.DictWriter(fichier, fieldnames=champs)
        writer.writeheader()
        for ligne in lignes:
            writer.writerow({champ: ligne.get(champ, "") for champ in champs})


def _afficher_resumes(lignes, versions):
    """Affiche les moyennes de Dice et d'IoU par version et sous-ensemble."""
    for version in versions:
        for split in ORDRE_SPLIT:
            selection = [
                ligne
                for ligne in lignes
                if ligne["version"] == version and ligne["split"] == split
            ]
            if not selection:
                continue
            dice_moyen = sum(float(ligne["dice"]) for ligne in selection) / len(selection)
            iou_moyen = sum(float(ligne["iou"]) for ligne in selection) / len(selection)
            print(
                f"{version} / {split} (n={len(selection)}) : "
                f"Dice={dice_moyen:.4f} IoU={iou_moyen:.4f}"
            )


def main():
    """Point d'entrée du protocole d'évaluation V0."""
    parser = argparse.ArgumentParser(description="Évalue les versions de segmentation.")
    parser.add_argument(
        "--versions",
        nargs="+",
        help="Versions à exécuter (par défaut : toutes celles de pipeline.VERSIONS).",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Remplace seulement les lignes des versions exécutées.",
    )
    args = parser.parse_args()

    if args.versions:
        inconnues = [nom for nom in args.versions if nom not in pipeline.VERSIONS]
        if inconnues:
            parser.error("Version(s) inconnue(s) : " + ", ".join(inconnues))
        versions = []
        for nom in args.versions:
            if nom not in versions:
                versions.append(nom)
    else:
        versions = list(pipeline.VERSIONS)

    split = dataset.load_split()
    mesures_forme, noms_mesures = _charger_mesures_forme()
    if mesures_forme is None:
        print("mesures de forme absentes : en attente du module de C")

    nouvelles = []
    for version in versions:
        for nom_split in ORDRE_SPLIT:
            for ident in split[nom_split]:
                image_rgb, reference = dataset.load_pair(ident)
                prediction = pipeline.run_version(version, image_rgb)
                resultat = metrics.scores(prediction, reference)

                ligne = {
                    "version": version,
                    "split": nom_split,
                    "image_id": ident,
                    "dice": resultat["dice"],
                    "iou": resultat["iou"],
                }

                # Les mesures de forme restent optionnelles et viennent de src.measures.
                if mesures_forme is not None:
                    # Si compute_measures échoue sur un masque, on signale l'erreur
                    # et on continue avec des NaN pour cette image (fichier de C intact).
                    for prefixe, masque in (("pred", prediction), ("ref", reference)):
                        try:
                            mesures = mesures_forme(masque)
                        except Exception as erreur:
                            print(
                                "Mesures de forme en échec "
                                f"({version}/{nom_split}/{ident}, {prefixe}) : {erreur}"
                            )
                            mesures = {nom: float("nan") for nom in noms_mesures}
                        for nom, valeur in mesures.items():
                            ligne[f"{prefixe}_{nom}"] = valeur

                _sauver_masque(
                    prediction,
                    config.RACINE / "experiments" / "masks" / version / f"{ident}.png",
                )
                nouvelles.append(ligne)

    csv_path = config.RACINE / "experiments" / "results.csv"
    anciennes, _ = _lire_csv(csv_path)
    if args.append:
        anciennes = [
            ligne for ligne in anciennes if ligne.get("version") not in set(versions)
        ]
    else:
        anciennes = []

    toutes = anciennes + nouvelles
    toutes.sort(key=_cle_tri)

    champs = list(CHAMPS_BASE)
    for ligne in toutes:
        for champ in ligne:
            if champ not in champs:
                champs.append(champ)

    _ecrire_csv(csv_path, toutes, champs)
    print(f"CSV écrit : {csv_path} ({len(toutes)} lignes, {len(nouvelles)} nouvelles)")
    _afficher_resumes(nouvelles, versions)


if __name__ == "__main__":
    main()
