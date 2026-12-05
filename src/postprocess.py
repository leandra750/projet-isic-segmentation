"""Post-traitement du masque (responsable : N). clean_mask sert aussi a nettoyer la REFERENCE (protocole)."""
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label, regionprops
from skimage.morphology import disk


def clean_mask(m):
    """Plus grande composante connexe + remplissage des trous."""
    m = m.astype(bool)
    lab = label(m)
    if lab.max() == 0:
        return m
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    return ndi.binary_fill_holes(lab == sizes.argmax())


def post_none(m):
    """V0 : aucun post-traitement."""
    return m.astype(bool)


def post_largest(m):
    """Seulement plus grande composante + trous remplis (sans morphologie)."""
    return clean_mask(m)


def post_clean(m, radius=3):
    """Ouverture + fermeture morphologiques, puis plus grande composante et trous remplis."""
    se = disk(radius)
    m = ndi.binary_closing(ndi.binary_opening(m.astype(bool), se), se)
    return clean_mask(m)


def post_not_border(m, margin=2):
    """Garde la plus grande composante qui NE TOUCHE PAS le bord de l'image, remplit les trous.
    Si toutes les composantes touchent le bord, repli sur la plus grande."""
    m = m.astype(bool)
    lab = label(m)
    if lab.max() == 0:
        return m
    h, w = m.shape
    best, best_area = None, 0
    for r in regionprops(lab):
        y0, x0, y1, x1 = r.bbox
        if y0 <= margin or x0 <= margin or y1 >= h - margin or x1 >= w - margin:
            continue
        if r.area > best_area:
            best, best_area = r.label, r.area
    if best is None:
        return clean_mask(m)
    return ndi.binary_fill_holes(lab == best)


def post_central(m, radius=3, min_rel_area=0.1):
    """Comme post_clean (ouverture/fermeture rayon 3) MAIS le choix de la composante change :
    parmi les composantes d'aire >= 10 % de la plus grande, on garde celle dont le centre est
    le plus proche du centre de l'image (les lesions sont en general cadrees au centre).
    Un seul changement par rapport a V2b : la regle de choix de la composante."""
    se = disk(radius)
    m = ndi.binary_closing(ndi.binary_opening(m.astype(bool), se), se)
    lab = label(m)
    if lab.max() == 0:
        return m
    h, w = m.shape
    props = regionprops(lab)
    amax = max(r.area for r in props)
    cands = [r for r in props if r.area >= min_rel_area * amax]
    best = min(cands, key=lambda r: np.hypot(r.centroid[0] - h / 2, r.centroid[1] - w / 2))
    return ndi.binary_fill_holes(lab == best.label)
