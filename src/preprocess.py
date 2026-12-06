import cv2
import numpy as np
from sklearn.decomposition import PCA


# ==============================================================================
# 1. Suppression des poils
# ==============================================================================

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
    Retourne (clean_rgb_uint8, hair_mask_0_1).
    """
    rgb = np.clip(np.asarray(img_rgb), 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    k = max(3, int(kernel_size) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    hair_mask = (blackhat > hair_thresh).astype(np.uint8) * 255
    if dilate_iter > 0:
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        hair_mask = cv2.dilate(hair_mask, dil_k, iterations=dilate_iter)

    img_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    clean_bgr = cv2.inpaint(
        img_bgr,
        hair_mask,
        inpaintRadius=inpaint_radius,
        flags=cv2.INPAINT_TELEA,
    )
    clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)

    return clean_rgb, (hair_mask > 0).astype(np.uint8)


# ==============================================================================
# 2. Normalisations colorimétriques (Gray World + L* conservé pour ablation)
# ==============================================================================

def normalize_gray_world(img_rgb: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Équilibrage des blancs par l'hypothèse Gray World sur une image RGB uint8 :
    ramène la moyenne de chaque canal vers la moyenne globale des trois canaux.
    Retourne une image RGB 2D/3D en uint8.
    """
    rgb = np.clip(np.asarray(img_rgb), 0, 255).astype(np.float32)
    channel_means = np.mean(rgb, axis=(0, 1))
    gray_mean = float(np.mean(channel_means))

    gains = gray_mean / (channel_means + eps)
    balanced = rgb * gains[None, None, :]
    return np.clip(balanced, 0, 255).astype(np.uint8)


def normalize_l_star(
    l_u8: np.ndarray,
    bg_sigma: float = 35.0,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Normalisation sur L* (conservée à titre comparatif / ablation) :
    1) Corrige l'éclairage non uniforme via division par un fond L* lissé.
    2) Rehausse le contraste local via CLAHE sur uint8.
    """
    arr = np.asarray(l_u8)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.5:
        arr = arr * 255.0

    l_f = np.clip(arr, 0, 255).astype(np.float32)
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

    if center_mean > border_mean:
        proj_2d = -proj_2d

    mn, mx = float(proj_2d.min()), float(proj_2d.max())
    if mx - mn < 1e-8:
        return np.zeros((h, w), dtype=np.uint8)

    return np.clip(255.0 * (proj_2d - mn) / (mx - mn), 0, 255).astype(np.uint8)


# ==============================================================================
# 3. Passage de RGB (H x W x 3) vers 2D uint8 (ou RGB normalisé)
# ==============================================================================

def pre_grayworld_nohair(img_rgb: np.ndarray) -> np.ndarray:
    """
    Suppression des poils puis normalisation Gray World sur image RGB 3 canaux (uint8).
    Utile si un modèle aval attend une image couleur normalisée.
    """
    clean_rgb, _ = suppression_poils(img_rgb)
    return normalize_gray_world(clean_rgb)


def pre_blue_grayworld_nohair(img_rgb: np.ndarray) -> np.ndarray:
    """
    Pipeline recommandé pour Otsu / segmentation 2D :
    Suppression des poils -> Gray World -> extraction du Canal Bleu (B) en 2D uint8.
    """
    clean_rgb, _ = suppression_poils(img_rgb)
    gw_rgb = normalize_gray_world(clean_rgb)
    return gw_rgb[:, :, 2].astype(np.uint8)


def pre_L(img_rgb: np.ndarray) -> np.ndarray:
    """V0 : canal L* brut (sans suppression de poils ni normalisation)."""
    rgb = np.clip(np.asarray(img_rgb), 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0]


def pre_L_nohair(img_rgb: np.ndarray) -> np.ndarray:
    """V1 : suppression des poils uniquement, puis canal L* brut."""
    clean_rgb, _ = suppression_poils(img_rgb)
    return cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2LAB)[:, :, 0]


def pre_L_nohair_norm(img_rgb: np.ndarray) -> np.ndarray:
    """Variante ablation : suppression des poils puis normalisation sur L*."""
    clean_rgb, _ = suppression_poils(img_rgb)
    l_ch = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2LAB)[:, :, 0]
    return normalize_l_star(l_ch)


def pre_blue_nohair(img_rgb: np.ndarray) -> np.ndarray:
    """Suppression des poils puis canal Bleu brut (sans normalisation)."""
    clean_rgb, _ = suppression_poils(img_rgb)
    return clean_rgb[:, :, 2].astype(np.uint8)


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


# Alias principal du pipeline retenu
preprocess_default = pre_blue_grayworld_nohair
