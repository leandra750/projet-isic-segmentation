import cv2
import numpy as np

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

# normalisation de la couleur avec la methode de l_star
def normalize_l_star(
    l_u8: np.ndarray,
    bg_sigma: float = 35.0,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Méthode unique de normalisation retenue (sur L*) :
    1) Corrige l'éclairage non uniforme (vignettage) via division par un fond L* lissé.
    2) Rehausse modérément le contraste local via CLAHE.
    """
    l_f = l_u8.astype(np.float32)
    illum = cv2.GaussianBlur(l_f, (0, 0), sigmaX=bg_sigma, sigmaY=bg_sigma)
    mean_illum = float(illum.mean()) + 1e-8
    l_corr = np.clip((l_f / (illum + 1e-8)) * mean_illum, 0, 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(l_corr)



# INTERFACE PUBLIQUE POUR pipeline.py : RGB (256x256x3) -> 2D uint8


def pre_L(img_rgb: np.ndarray) -> np.ndarray:
    """Baseline V0 : canal L* brut (sans suppression de poils ni normalisation)."""
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)[:, :, 0]

# le canal choisi est bleu 
def pre_best(img_rgb: np.ndarray) -> np.ndarray:
    """
    Pipeline retenu :
    1) Suppression des poils (black-hat + Telea) sur RGB
    2) Normalisation d'éclairage et de contraste sur L*
    3) Extraction du canal Bleu (indice 2 en RGB)
    """
    clean_rgb, _ = suppression_poils(img_rgb)
    lab = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = normalize_l_star(lab[:, :, 0])
    norm_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return norm_rgb[:, :, 2]


def pre_L_norm_only(img_rgb: np.ndarray) -> np.ndarray:
    """Variante de contrôle conservant le canal L* normalisé (pour comparaison d'ablation)."""
    clean_rgb, _ = suppression_poils(img_rgb)
    l_ch = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2LAB)[:, :, 0]
    return normalize_l_star(l_ch)
