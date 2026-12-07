"""Exécute les versions de segmentation, écrit le CSV et les masques prédits."""

import argparse
import csv

import cv2
import numpy as np
from skimage.measure import perimeter_crofton

from src import config, dataset, metrics, pipeline
from src.measures import compute_measures


CHAMPS_BASE = ["version", "split", "image_id", "dice", "iou"]
ORDRE_SPLIT = {"train": 0, "val": 1, "test": 2}
VERSION_UNET = "UNet_ResNet34_MC"
PASSES_MC = 10
TAILLE_LOT_UNET = 8
CHAMPS_RESULTATS_UNET = [
    "version",
    "split",
    "image_id",
    "dice",
    "iou",
    "pred_area",
    "ref_area",
    "pred_perimeter_crofton",
    "ref_perimeter_crofton",
    "pred_circularity_crofton",
    "ref_circularity_crofton",
    "mean_mc_uncertainty",
    "uncertainty_on_errors",
    "uncertainty_on_correct_pixels",
]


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
            writer.writerow(
                {
                    champ: (
                        ""
                        if isinstance(ligne.get(champ), (float, np.floating))
                        and not np.isfinite(ligne[champ])
                        else ligne.get(champ, "")
                    )
                    for champ in champs
                }
            )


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


def _mesures_resume(masque):
    """Renvoie les trois mesures morphologiques conservées dans results_test.csv."""
    aire = int(np.count_nonzero(masque))
    if aire < 30:
        return float(aire), float("nan"), float("nan")

    perimetre = float(perimeter_crofton(masque, directions=4))
    circularite = (
        4.0 * np.pi * aire / (perimetre * perimetre)
        if perimetre > 0
        else float("nan")
    )
    return float(aire), perimetre, float(circularite)


def _ligne_resultat_test(version, ident, prediction, reference, incertitude=None):
    """Construit une ligne compatible avec le CSV de l'évaluation U-Net existant."""
    scores = metrics.scores(prediction, reference)
    aire_pred, per_pred, circ_pred = _mesures_resume(prediction)
    aire_ref, per_ref, circ_ref = _mesures_resume(reference)
    ligne = {
        "version": version,
        "split": "test",
        "image_id": ident,
        "dice": scores["dice"],
        "iou": scores["iou"],
        "pred_area": aire_pred,
        "ref_area": aire_ref,
        "pred_perimeter_crofton": per_pred,
        "ref_perimeter_crofton": per_ref,
        "pred_circularity_crofton": circ_pred,
        "ref_circularity_crofton": circ_ref,
    }
    if incertitude is not None:
        erreurs = prediction != reference
        ligne["mean_mc_uncertainty"] = float(incertitude.mean())
        ligne["uncertainty_on_errors"] = (
            float(incertitude[erreurs].mean()) if erreurs.any() else float("nan")
        )
        ligne["uncertainty_on_correct_pixels"] = (
            float(incertitude[~erreurs].mean()) if (~erreurs).any() else float("nan")
        )
    return ligne


def _evaluer_unet(split, model, device):
    """Évalue le checkpoint U-Net sur test et actualise son CSV dédié."""
    from src.unet_model import predict_mc, prepare_images, seed_inference

    seed_inference(config.SEED)
    identifiants = split["test"]
    lignes = []
    dossier_masques = config.RACINE / "experiments" / "masks"

    for debut in range(0, len(identifiants), TAILLE_LOT_UNET):
        lot_ids = identifiants[debut : debut + TAILLE_LOT_UNET]
        paires = [dataset.load_pair(ident) for ident in lot_ids]
        images_rgb = [paire[0] for paire in paires]
        references = [paire[1] for paire in paires]
        tenseur = prepare_images(images_rgb, device)
        probabilites, incertitudes = predict_mc(model, tenseur, repeats=PASSES_MC)
        predictions = probabilites[:, 0].cpu().numpy() >= 0.5
        cartes_incertitude = incertitudes[:, 0].cpu().numpy()

        for index, ident in enumerate(lot_ids):
            prediction = predictions[index]
            reference = references[index]
            incertitude = cartes_incertitude[index]
            image_rgb = images_rgb[index]
            baseline = pipeline.run_version("V0_otsu_L", image_rgb)

            lignes.append(_ligne_resultat_test("V0_otsu_L", ident, baseline, reference))
            lignes.append(
                _ligne_resultat_test(
                    VERSION_UNET, ident, prediction, reference, incertitude=incertitude
                )
            )
            _sauver_masque(
                baseline,
                dossier_masques / "V0_otsu_L" / f"{ident}.png",
            )
            _sauver_masque(
                prediction,
                dossier_masques / VERSION_UNET / f"{ident}.png",
            )

        traitees = min(debut + len(lot_ids), len(identifiants))
        print(f"U-Net : {traitees}/{len(identifiants)} images test")

    chemin_csv = config.RACINE / "experiments" / "unet" / "results_test.csv"
    _ecrire_csv(chemin_csv, lignes, CHAMPS_RESULTATS_UNET)
    print(f"Résultats U-Net écrits : {chemin_csv} ({len(lignes)} lignes)")
    _afficher_resumes(lignes, ["V0_otsu_L", VERSION_UNET])


def main():
    """Évalue les versions classiques et le checkpoint U-Net du projet."""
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
    parser.add_argument(
        "--skip-unet",
        action="store_true",
        help="N'exécute que le pipeline classique, sans charger le checkpoint U-Net.",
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

    if not args.skip_unet and "V0_otsu_L" not in pipeline.VERSIONS:
        parser.error("L'évaluation U-Net nécessite la version de référence V0_otsu_L.")

    modele_unet = appareil_unet = None
    if not args.skip_unet:
        try:
            from src.unet_model import load_unet_model

            modele_unet, appareil_unet = load_unet_model(
                config.RACINE / "models" / "unet_resnet34_best.pth"
            )
        except (ImportError, OSError, RuntimeError) as erreur:
            parser.error(
                "Impossible de préparer l'évaluation U-Net. Vérifiez les dépendances "
                f"PyTorch/torchvision et le checkpoint : {erreur}"
            )

    split = dataset.load_split()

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

                mesures_pred = compute_measures(prediction)
                mesures_ref = compute_measures(reference)
                for nom, valeur in mesures_pred.items():
                    ligne[f"pred_{nom}"] = valeur
                for nom, valeur in mesures_ref.items():
                    ligne[f"ref_{nom}"] = valeur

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

    if modele_unet is not None:
        _evaluer_unet(split, modele_unet, appareil_unet)


if __name__ == "__main__":
    main()
