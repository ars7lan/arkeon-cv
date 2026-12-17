from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_METADATA_PATH = PROJECT_ROOT / "data" / "processed_metadata.csv"


def compute_fft_magnitude(gray_img: np.ndarray, apply_window: bool = True) -> np.ndarray:
    """2B FFT ile merkeze kaydırılmış logaritmik genlik spektrumunu üretir."""
    img_float = gray_img.astype(np.float32)

    if apply_window:
        h, w = img_float.shape
        hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
        img_float = img_float * hann

    f_shift = np.fft.fftshift(np.fft.fft2(img_float))
    log_magnitude = np.log1p(np.abs(f_shift))
    return cv2.normalize(log_magnitude, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)


def compute_log_polar(img: np.ndarray) -> np.ndarray:
    """Yuvarlak sikkeyi düz şerit (Log-Polar) görünümüne açar."""
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    max_radius = min(w, h) / 2.0

    return cv2.warpPolar(
        img,
        dsize=(w, h),
        center=center,
        maxRadius=max_radius,
        flags=cv2.WARP_POLAR_LOG + cv2.INTER_LINEAR + cv2.WARP_FILL_OUTLIERS
    )


def extract_rotation_invariant_descriptor(
    enhanced_gray: np.ndarray,
    grid_size: int = 16
) -> np.ndarray:
    """Sikke dönük olsa bile aynı kalan özet sayı vektörünü üretir."""
    fft_mag = compute_fft_magnitude(enhanced_gray, apply_window=True)
    log_polar_spec = compute_log_polar(fft_mag)
    invariant_spec = compute_fft_magnitude(log_polar_spec, apply_window=False)

    h, w = invariant_spec.shape
    cy, cx = h // 2, w // 2
    half = grid_size // 2
    vec = invariant_spec[cy - half : cy + half, cx - half : cx + half].astype(np.float32).ravel()

    norm = np.linalg.norm(vec)
    if norm > 1e-8:
        vec = vec / norm
    return vec


def estimate_rotation_angle(img_ref: np.ndarray, img_query: np.ndarray) -> float:
    """İki şerit arasındaki yukarı/aşağı kaymadan dönme açısını (derece) bulur."""
    lp_ref = compute_log_polar(img_ref).astype(np.float32)
    lp_qry = compute_log_polar(img_query).astype(np.float32)

    (_, dy), _ = cv2.phaseCorrelate(lp_ref, lp_qry)
    angle_deg = (dy / float(lp_ref.shape[0])) * 360.0
    return float((angle_deg + 180.0) % 360.0 - 180.0)


def rotate_image_center(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Test için görüntüyü merkezinden belirtilen açı kadar döndürür."""
    h, w = img.shape[:2]
    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(img, rot_mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)


def run_day8_frequency_demo() -> None:
    if not PROCESSED_METADATA_PATH.exists():
        raise FileNotFoundError(
            f"{PROCESSED_METADATA_PATH} bulunamadı. Önce day7_pipeline.py çalıştırılmalıdır."
        )

    df = pd.read_csv(PROCESSED_METADATA_PATH)
    sample_row = df[df["source"] == "corpus_nummorum"].iloc[0]
    coin_0 = cv2.imread(str(PROJECT_ROOT / sample_row["processed_enhanced_path"]), cv2.IMREAD_GRAYSCALE)

    test_angle = 60.0
    coin_60 = rotate_image_center(coin_0, test_angle)

    fft_0 = compute_fft_magnitude(coin_0)
    fft_60 = compute_fft_magnitude(coin_60)
    lp_0 = compute_log_polar(coin_0)
    lp_60 = compute_log_polar(coin_60)

    estimated_angle = estimate_rotation_angle(coin_0, coin_60)
    cosine_sim = float(np.dot(
        extract_rotation_invariant_descriptor(coin_0),
        extract_rotation_invariant_descriptor(coin_60)
    ))

    print("=" * 60)
    print("GÜN 8: FREKANS BÖLGESİ & LOG-POLAR DOĞRULAMA RAPORU")
    print("=" * 60)
    print(f"Uygulanan Gerçek Dönme Açısı : {test_angle:.2f}°")
    print(f"Tahmin Edilen Dönme Açısı    : {estimated_angle:.2f}° (İşaret yönü temsil eder)")
    print(f"Dönmeden Bağımsız Benzerlik  : {cosine_sim:.4f} (Maksimum: 1.0000)")
    print("=" * 60)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    axes[0, 0].imshow(coin_0, cmap="gray")
    axes[0, 0].set_title("1. Orijinal Sikke (0°)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(fft_0, cmap="inferno")
    axes[0, 1].set_title("2. FFT Deseni (0°)")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(lp_0, cmap="gray")
    axes[0, 2].set_title("3. Düz Şerit / Log-Polar (0°)")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(coin_60, cmap="gray")
    axes[1, 0].set_title(f"4. Döndürülmüş Sikke ({test_angle:.0f}°)")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(fft_60, cmap="inferno")
    axes[1, 1].set_title(f"5. FFT Deseni ({test_angle:.0f}°)")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(lp_60, cmap="gray")
    axes[1, 2].set_title(f"6. Düz Şerit (Kayma -> {estimated_angle:.1f}°)")
    axes[1, 2].axis("off")

    plt.tight_layout()
    output_dir = PROJECT_ROOT / "outputs" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "day8_frequency_logpolar.png"
    plt.savefig(out_file, dpi=150)
    print(f"Görsel kaydedildi: {out_file}")
    plt.show()


if __name__ == "__main__":
    run_day8_frequency_demo()
