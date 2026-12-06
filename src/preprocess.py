import cv2
import numpy as np
from sklearn.decomposition import PCA

# suppression des poils

def suppression_poils(
    img_rgb: np.ndarray,
    kernel_size: int = 13,
    hair_thresh: int = 18,
    dilate_iter: int = 2,
    inpaint_radius: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Supprime les poils sombres par transformation black-hat sur la luminance,
    dilatation du masque puis inpainting de Telea sur l'image RGB.
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    hair_mask = (blackhat > hair_thresh).astype(np.uint8) * 255
    if dilate_iter > 0:
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        hair_mask = cv2.dilate(hair_mask, dil_k, iterations=dilate_iter)

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    clean_bgr = cv2.inpaint(img_bgr, hair_mask, inpaintRadius=inpaint_radius, flags=cv2.INPAINT_TELEA)
    clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)

    return clean_rgb, (hair_mask > 0).astype(np.uint8)

# normalisation de couleur par la methode L_star
def normalize_l_star(
    l_u8: np.ndarray,
    bg_sigma: float = 35.0,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Normalisation sur L* :
    1) Corrige l'éclairage non uniforme (vignettage) via division par un fond L* lissé.
    2) Rehausse modérément le contraste local via CLAHE.
    """
    l_f = l_u8.astype(np.float32)
    illum = cv2.GaussianBlur(l_f, (0, 0), sigmaX=bg_sigma, sigmaY=bg_sigma)
    mean_illum = float(illum.mean()) + 1e-8
    l_corr = np.clip((l_f / (illum + 1e-8)) * mean_illum, 0, 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(l_corr)

def _orient_lesion_darker_2d(proj_2d: np.ndarray, border_frac: float = 0.12) -> np.ndarray:
    """
    Oriente une carte continue 2D de sorte que la région centrale (lésion probable)
    ait une intensité plus faible (plus sombre) que la bordure (peau probable).
    """
    h, w = proj_2d.shape
    b_h = max(1, int(round(h * border_frac)))
    b_w = max(1, int(round(w * border_frac)))

    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:b_h, :] = True
    border_mask[-b_h:, :] = True
    border_mask[:, :b_w] = True
    border_mask[:, -b_w:] = True

    center_mask = ~border_mask
    border_mean = float(proj_2d[border_mask].mean())
    center_mean = float(proj_2d[center_mask].mean())

    # Si le centre est plus clair que la bordure, on inverse le signe
    if center_mean > border_mean:
        proj_2d = -proj_2d

    mn, mx = float(proj_2d.min()), float(proj_2d.max())
    if mx - mn < 1e-8:
        return np.zeros((h, w), dtype=np.uint8)

    return np.clip(255.0 * (proj_2d - mn) / (mx - mn), 0, 255).astype(np.uint8)


#______________________passage de : RGB (256x256x3)  a 2D uint8___________________________________


def pre_L(img_rgb: np.ndarray) -> np.ndarray:
    """V0 : canal L* brut (sans suppression de poils ni normalisation)."""
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)[:, :, 0]

# mesure l'apport pur de la suppression des poils
def pre_L_nohair(img_rgb: np.ndarray) -> np.ndarray:
    """V1 : suppression des poils uniquement, puis canal L* brut."""
    clean_rgb, _ = suppression_poils(img_rgb)
    return cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2LAB)[:, :, 0]

#mesure l'apport pur de la normalisation sur L*.
def pre_L_nohair_norm(img_rgb: np.ndarray) -> np.ndarray:
    """Étape +1 (par rapport à pre_L_nohair) : ajout de la normalisation sur L* uniquement."""
    clean_rgb, _ = suppression_poils(img_rgb)
    l_ch = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2LAB)[:, :, 0]
    return normalize_l_star(l_ch)

#mesure l'apport pur du choix du canal Bleu.
def pre_blue_nohair_norm(img_rgb: np.ndarray) -> np.ndarray:
    """Étape +1 (par rapport à pre_L_nohair_norm) : extraction du canal Bleu après nettoyage et normalisation L*."""
    clean_rgb, _ = suppression_poils(img_rgb)
    lab = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = normalize_l_star(lab[:, :, 0])
    norm_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return norm_rgb[:, :, 2]

def pre_blue_nohair(img_rgb: np.ndarray) -> np.ndarray:
    """Suppression des poils puis canal Bleu brut (sans normalisation)."""
    clean_rgb, _ = suppression_poils(img_rgb)
    return clean_rgb[:, :, 2]

def pre_pca_nohair(img_rgb: np.ndarray) -> np.ndarray:
    """
    Suppression des poils puis première composante principale (PC1) de la PCA sur RGB,
    orientée pour que la lésion apparaisse plus sombre que la peau (uint8).
    """
    clean_rgb, _ = suppression_poils(img_rgb)
    h, w, c = clean_rgb.shape
    pixels = clean_rgb.reshape(-1, c).astype(np.float32)

    pca = PCA(n_components=1, random_state=42)
    pc1 = pca.fit_transform(pixels)[:, 0].reshape(h, w)

    return _orient_lesion_darker_2d(pc1)
