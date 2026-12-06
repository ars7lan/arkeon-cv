from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA_PATH = PROJECT_ROOT / "data" / "metadata.csv"


def resize_keep_aspect(img: np.ndarray, max_dim: int = 800) -> np.ndarray:
    """Büyük telefon fotoğraflarını en-boy oranını koruyarak çalışma boyutuna ölçekler."""
    height, width = img.shape[:2]
    longest_side = max(height, width)
    if longest_side <= max_dim:
        return img

    scale = max_dim / float(longest_side)
    new_width = int(round(width * scale))
    new_height = int(round(height * scale))
    return cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)


def to_grayscale(img_bgr: np.ndarray) -> np.ndarray:
    """BGR görüntüyü tek kanallı gri tonlamaya çevirir."""
    if len(img_bgr.shape) == 2:
        return img_bgr
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


def apply_global_hist_eq(gray: np.ndarray) -> np.ndarray:
    """Standart (küresel) histogram eşitleme uygular."""
    return cv2.equalizeHist(gray)


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: tuple[int, int] = (8, 8)
) -> np.ndarray:
    """Aşınmış sikke kabartmalarını belirginleştirmek için CLAHE uygular."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def apply_gaussian_blur(img: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Doğrusal Gaussian süzgeci ile yüksek frekanslı kamera gürültüsünü yumuşatır."""
    return cv2.GaussianBlur(img, (kernel_size, kernel_size), sigmaX=0)


def apply_median_blur(img: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Doğrusal olmayan Medyan süzgeci ile noktasal korozyon pürüzlerini temizler."""
    return cv2.medianBlur(img, kernel_size)


def apply_bilateral_filter(
    img: np.ndarray,
    diameter: int = 7,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0
) -> np.ndarray:
    """Kabartma ve yazıt kenarlarını koruyarak yüzey pürüzlerini yumuşatır."""
    return cv2.bilateralFilter(img, d=diameter, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def preprocess_image(
    img_bgr: np.ndarray,
    max_dim: int = 800,
    use_clahe: bool = True,
    filter_type: str = "bilateral"
) -> np.ndarray:
    """
    Tüm ARKEON hattının kullanacağı standart ön işleme boru hattı.
    filter_type seçenekleri: 'none', 'gaussian', 'median', 'bilateral'
    """
    resized = resize_keep_aspect(img_bgr, max_dim=max_dim)
    gray = to_grayscale(resized)

    enhanced = apply_clahe(gray) if use_clahe else gray

    if filter_type == "gaussian":
        return apply_gaussian_blur(enhanced, kernel_size=5)
    if filter_type == "median":
        return apply_median_blur(enhanced, kernel_size=5)
    if filter_type == "bilateral":
        return apply_bilateral_filter(enhanced, diameter=7, sigma_color=50.0, sigma_space=50.0)
    return enhanced


def run_day4_filter_comparison() -> None:
    """CLAHE sonrası Gaussian, Medyan ve Bilateral filtrelerinin kenar koruma başarımını kıyaslar."""
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata dosyası bulunamadı: {METADATA_PATH}")

    df = pd.read_csv(METADATA_PATH)
    cn_sample_path = PROJECT_ROOT / df[df["source"] == "corpus_nummorum"].iloc[0]["relative_path"]
    phone_sample_path = PROJECT_ROOT / df[df["source"] == "phone_photos"].iloc[0]["relative_path"]

    samples = [
        ("Corpus Nummorum", cn_sample_path),
        ("Telefon Fotoğrafı", phone_sample_path),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    for row_idx, (label, img_path) in enumerate(samples):
        bgr = cv2.imread(str(img_path))
        resized = resize_keep_aspect(bgr, max_dim=800)
        gray = to_grayscale(resized)
        clahe_img = apply_clahe(gray)

        gauss_img = apply_gaussian_blur(clahe_img, kernel_size=5)
        median_img = apply_median_blur(clahe_img, kernel_size=5)
        bilateral_img = apply_bilateral_filter(clahe_img, diameter=7, sigma_color=50.0, sigma_space=50.0)

        axes[row_idx, 0].imshow(clahe_img, cmap="gray")
        axes[row_idx, 0].set_title(f"{label}\n1. CLAHE (Filtresiz)")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(gauss_img, cmap="gray")
        axes[row_idx, 1].set_title("2. Gaussian Blur (5x5)")
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(median_img, cmap="gray")
        axes[row_idx, 2].set_title("3. Median Blur (5x5)")
        axes[row_idx, 2].axis("off")

        axes[row_idx, 3].imshow(bilateral_img, cmap="gray")
        axes[row_idx, 3].set_title("4. Bilateral Filter (Kenar Koruyucu)")
        axes[row_idx, 3].axis("off")

    plt.tight_layout()
    output_dir = PROJECT_ROOT / "outputs" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "day4_filter_comparison.png"
    plt.savefig(out_file, dpi=150)
    print(f"Gün 4 filtre karşılaştırma görseli kaydedildi: {out_file}")
    plt.show()


if __name__ == "__main__":
    run_day4_filter_comparison()
