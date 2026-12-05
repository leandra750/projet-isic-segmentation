"""Métriques d'évaluation de la segmentation (Dice et IoU) et comparaison de versions."""

import numpy as np
from scipy import stats


def _masques(pred, ref):
    """Convertit deux masques en booléen et vérifie leur forme."""
    pred = np.asarray(pred, dtype=bool)
    ref = np.asarray(ref, dtype=bool)
    if pred.ndim != 2 or ref.ndim != 2:
        raise ValueError("Les masques doivent être des tableaux 2D.")
    if pred.shape != ref.shape:
        raise ValueError("Les masques doivent avoir la même forme.")
    return pred, ref


def dice(pred, ref):
    """Calcule le Dice entre deux masques ; 1.0 si les deux sont vides."""
    pred, ref = _masques(pred, ref)
    intersection = np.count_nonzero(pred & ref)
    total = np.count_nonzero(pred) + np.count_nonzero(ref)
    if total == 0:
        return 1.0
    return float(2.0 * intersection / total)


def iou(pred, ref):
    """Calcule l'IoU entre deux masques ; 1.0 si les deux sont vides."""
    pred, ref = _masques(pred, ref)
    intersection = np.count_nonzero(pred & ref)
    union = np.count_nonzero(pred | ref)
    if union == 0:
        return 1.0
    return float(intersection / union)


def scores(pred, ref):
    """Renvoie le Dice et l'IoU sous forme de dictionnaire."""
    return {"dice": dice(pred, ref), "iou": iou(pred, ref)}


SPLITS_CONNUS = ("train", "val", "test")


def _decouper_split(split):
    """Découpe un split simple ou regroupé (« train+val ») en sous-ensembles valides.

    Le regroupement conserve l'appariement par ``image_id`` : chaque image doit
    apparaître une seule fois par version dans l'ensemble demandé.
    """
    if not isinstance(split, str):
        raise ValueError(f"Split invalide : {split!r}")
    morceaux = [morceau.strip() for morceau in split.split("+")]
    if not morceaux or any(not morceau for morceau in morceaux):
        raise ValueError(f"Split invalide : {split!r}")
    if len(set(morceaux)) != len(morceaux):
        raise ValueError(f"Split invalide (sous-ensemble répété) : {split!r}")
    inconnus = [morceau for morceau in morceaux if morceau not in SPLITS_CONNUS]
    if inconnus:
        raise ValueError(
            f"Split invalide : {split!r}. Utilisez {'/'.join(SPLITS_CONNUS)} "
            "ou une combinaison avec '+' (ex. 'train+val')."
        )
    return morceaux


def compare_versions(
    df,
    version_a,
    version_b,
    metric="dice",
    split="val",
    n_boot=10000,
    seed=42,
    alpha=0.05,
):
    """Compare deux versions appariées par image avec bootstrap et Wilcoxon.

    ``version_a`` est la référence et ``version_b`` la candidate. Le split peut
    être simple (``train``, ``val``, ``test``) ou regroupé (``train+val``) ; dans
    ce cas les images des sous-ensembles sont mises en commun et appariées par
    ``image_id``. Les deux versions doivent couvrir exactement les mêmes images
    du sous-ensemble demandé, sinon une ValueError explicite est levée.
    """
    if metric not in df.columns:
        raise ValueError(f"Colonne de métrique absente : {metric!r}")

    splits = _decouper_split(split)
    # On restreint au(x) sous-ensemble(s) demandé(s) puis on indexe par image.
    sous_ensemble = df[df["split"].isin(splits)]
    scores_a = sous_ensemble[sous_ensemble["version"] == version_a].set_index("image_id")[metric]
    scores_b = sous_ensemble[sous_ensemble["version"] == version_b].set_index("image_id")[metric]

    # Un doublon d'image fausserait l'appariement : on refuse explicitement.
    for nom, serie in ((version_a, scores_a), (version_b, scores_b)):
        if serie.index.has_duplicates:
            raise ValueError(f"La version {nom!r} contient des image_id en double pour {split!r}.")

    ids_a = set(scores_a.index)
    ids_b = set(scores_b.index)
    if ids_a != ids_b:
        seulement_a = sorted(ids_a - ids_b)[:5]
        seulement_b = sorted(ids_b - ids_a)[:5]
        raise ValueError(
            f"Les versions {version_a!r} et {version_b!r} ne couvrent pas exactement "
            f"les mêmes images pour le split {split!r} "
            f"(uniques à {version_a!r} : {seulement_a}, uniques à {version_b!r} : {seulement_b})."
        )

    if not ids_a:
        raise ValueError(
            f"Aucune image commune aux versions {version_a!r} et {version_b!r} "
            f"pour le split {split!r}."
        )

    # Réindexation dans le même ordre pour garantir l'appariement image par image.
    scores_b = scores_b.reindex(scores_a.index)
    a = scores_a.to_numpy(dtype=float)
    b = scores_b.to_numpy(dtype=float)

    # Différence par image d = score(b) - score(a) et différence moyenne.
    differences = b - a
    n = int(differences.size)
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    mean_diff = float(np.mean(differences))

    # IC bootstrap à 95 % de la différence moyenne (ré-échantillonnage des images).
    rng = np.random.default_rng(seed)
    tirages = rng.integers(0, n, size=(int(n_boot), n))
    moyennes_boot = differences[tirages].mean(axis=1)
    ci_low = float(np.percentile(moyennes_boot, 2.5))
    ci_high = float(np.percentile(moyennes_boot, 97.5))

    # Test de Wilcoxon apparié ; si toutes les différences sont nulles, p = 1.
    if np.all(differences == 0):
        p_wilcoxon = 1.0
    else:
        p_wilcoxon = float(stats.wilcoxon(a, b).pvalue)

    # Règle de conservation : amélioration moyenne ET IC excluant 0.
    ic_exclut_zero = ci_low > 0.0 or ci_high < 0.0
    kept = bool(mean_diff > 0.0 and ic_exclut_zero)
    wilcoxon_significatif = bool(p_wilcoxon < alpha)

    return {
        "version_a": version_a,
        "version_b": version_b,
        "metric": metric,
        "split": split,
        "n": n,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_wilcoxon": p_wilcoxon,
        "kept": kept,
        "wilcoxon_significant": wilcoxon_significatif,
    }
