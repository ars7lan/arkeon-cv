from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from src.preprocessing import resize_keep_aspect, to_grayscale
except ImportError:
    from preprocessing import resize_keep_aspect, to_grayscale

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA_PATH = PROJECT_ROOT / "data" / "metadata.csv"


# --- GÜN 5 FONKSİYONLARI (KENAR BULMA & EŞİKLEME) ---

def compute_sobel_edges(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """X ve Y yönündeki gradyan büyüklüğünü hesaplayarak sikke kabartma hatlarını çıkarır."""
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
    magnitude = cv2.magnitude(grad_x, grad_y)
    return cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)


def compute_canny_edges(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """Görüntünün medyan parlaklığına göre otomatik eşik belirleyerek Canny kenarlarını bulur."""
    median_val = float(np.median(gray))
    lower = int(max(0, (1.0 - sigma) * median_val))
    upper = int(min(255, (1.0 + sigma) * median_val))
    return cv2.Canny(gray, threshold1=lower, threshold2=upper)


def apply_otsu_threshold(channel: np.ndarray) -> np.ndarray:
    """Otsu algoritmasıyla otomatik eşik değeri bularak ikili (binary) maske üretir."""
    _, binary_mask = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary_mask


def apply_adaptive_threshold(
    channel: np.ndarray,
    block_size: int = 41,
    c_offset: int = 4
) -> np.ndarray:
    """Değişken ışık koşullarında yerel komşuluğa göre ikili maske üretir."""
    return cv2.adaptiveThreshold(
        channel,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=block_size,
        C=c_offset
    )


# --- GÜN 6 FONKSİYONLARI (RENK UZAYLARI, MORFOLOJİ VE ÇOK BANTLI ÇEMBER TESPİTİ) ---

def fix_mask_polarity(binary_mask: np.ndarray) -> np.ndarray:
    """Dış çerçeve piksellerine bakarak arka planın siyah (0), sikkenin beyaz (255) olmasını sağlar."""
    h, w = binary_mask.shape
    border = max(3, int(min(h, w) * 0.02))

    top = binary_mask[:border, :]
    bottom = binary_mask[-border:, :]
    left = binary_mask[:, :border]
    right = binary_mask[:, -border:]

    border_mean = np.mean(np.concatenate([top.ravel(), bottom.ravel(), left.ravel(), right.ravel()]))
    if border_mean > 127.0:
        return cv2.bitwise_not(binary_mask)
    return binary_mask


def clean_binary_mask(binary_mask: np.ndarray) -> np.ndarray:
    """Morfolojik Kapama ve Açma ile maskedeki gürültü ve boşlukları temizler."""
    mask = fix_mask_polarity(binary_mask)
    h, w = mask.shape

    k_size = max(5, int(round(min(h, w) * 0.02)))
    if k_size % 2 == 0:
        k_size += 1

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=2)

    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(opened)
    img_area = h * w
    for cnt in contours:
        if cv2.contourArea(cnt) > 0.008 * img_area:
            cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)

    return filled


def extract_contour_candidates(cleaned_mask: np.ndarray) -> list[tuple[int, int, int, float]]:
    """İkili maskeden dairesellik ve alan kriterini sağlayan tüm aday çemberleri çıkarır."""
    h, w = cleaned_mask.shape
    img_area = float(h * w)
    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.008 * img_area or area > 0.92 * img_area:
            continue

        perimeter = cv2.arcLength(cnt, closed=True)
        if perimeter <= 0:
            continue

        circularity = (4.0 * np.pi * area) / (perimeter * perimeter)
        if circularity < 0.55:
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        candidates.append((int(round(cx)), int(round(cy)), int(round(radius)), float(circularity)))

    return candidates


def extract_multiband_hough_candidates(channel: np.ndarray) -> list[tuple[int, int, int]]:
    """
    Büyük sahte çemberlerin küçük sikkeleri bastırmasını önlemek için
    Hough Çember Dönüşümünü 3 ayrı yarıçap bandında çalıştırır.
    """
    h, w = channel.shape
    min_dim = min(h, w)

    bands = [
        (int(min_dim * 0.08), int(min_dim * 0.19)),  # Uzak çekim (küçük sikke)
        (int(min_dim * 0.17), int(min_dim * 0.33)),  # Orta çekim
        (int(min_dim * 0.31), int(min_dim * 0.49)),  # Yakın çekim / Müze fotoğrafı
    ]

    candidates: list[tuple[int, int, int]] = []
    for min_r, max_r in bands:
        if max_r <= min_r + 5:
            continue
        circles = cv2.HoughCircles(
            channel,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(20, min_r),
            param1=85,
            param2=24,
            minRadius=min_r,
            maxRadius=max_r
        )
        if circles is not None:
            for c in circles[0, :5]:
                candidates.append((int(round(c[0])), int(round(c[1])), int(round(c[2]))))

    return candidates


def score_coin_candidate(
    gray: np.ndarray,
    sat: np.ndarray,
    lab_b: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    circularity_prior: float = 1.0
) -> float:
    """
    Bir aday çemberin gerçek sikke olma olasılığını 3 fiziksel ölçütle puanlar:
    1. Radyal Kenar Tamlığı: Çember çevresinin yüzde kaçında çembere dik güçlü kenar var?
    2. İç vs. Dış Halka Kontrastı: Çember içi ile hemen dışındaki arka plan ne kadar farklı?
    3. Kadraj Konumu: Sikkeler genellikle kadrajın merkez bölgesine yakın yer alır.
    """
    h, w = gray.shape
    if radius < 18:
        return 0.0

    # Çemberin görüntünün çok dışına taşmasını engelle
    if cx - radius < -0.15 * radius or cx + radius > w + 0.15 * radius:
        return 0.0
    if cy - radius < -0.15 * radius or cy + radius > h + 0.15 * radius:
        return 0.0

    num_samples = 72
    angles = np.linspace(0, 2.0 * np.pi, num_samples, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    # 1. Çevre boyunca radyal vs. teğetsel gradyan analizi
    best_completeness = 0.0
    best_radial_strength = 0.0

    for dr in (-2, -1, 0, 1, 2):
        r_curr = radius + dr
        xs = np.round(cx + r_curr * cos_a).astype(int)
        ys = np.round(cy + r_curr * sin_a).astype(int)

        valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if np.sum(valid) < num_samples * 0.65:
            continue

        gx = grad_x[ys[valid], xs[valid]]
        gy = grad_y[ys[valid], xs[valid]]
        ca = cos_a[valid]
        sa = sin_a[valid]

        radial_proj = np.abs(gx * ca + gy * sa)
        tangential_proj = np.abs(-gx * sa + gy * ca)
        # Ahşap damarı gibi teğetsel çizgileri cezalandır
        net_radial = np.maximum(0.0, radial_proj - 0.5 * tangential_proj)

        # Çevrenin yüzde kaçında net radyal kenar var? (Tamlık oranı: 0.0 - 1.0)
        completeness = float(np.mean(net_radial > 25.0))
        strength = float(np.median(net_radial))

        if completeness > best_completeness:
            best_completeness = completeness
            best_radial_strength = strength

    if best_completeness < 0.35:
        return 0.0

    # 2. Çember İçi (0.2r - 0.85r) vs. Hemen Dışı (1.08r - 1.32r) Renk/Parlaklık Farkı
    y_min = max(0, int(cy - 1.35 * radius))
    y_max = min(h, int(cy + 1.35 * radius))
    x_min = max(0, int(cx - 1.35 * radius))
    x_max = min(w, int(cx + 1.35 * radius))

    yy, xx = np.ogrid[y_min:y_max, x_min:x_max]
    dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2

    inner_mask = (dist_sq >= (0.20 * radius) ** 2) & (dist_sq <= (0.85 * radius) ** 2)
    outer_mask = (dist_sq >= (1.08 * radius) ** 2) & (dist_sq <= (1.32 * radius) ** 2)

    if np.sum(inner_mask) < 30 or np.sum(outer_mask) < 30:
        region_contrast = 15.0
    else:
        g_patch = gray[y_min:y_max, x_min:x_max]
        s_patch = sat[y_min:y_max, x_min:x_max]
        b_patch = lab_b[y_min:y_max, x_min:x_max]

        diff_gray = abs(float(np.mean(g_patch[inner_mask])) - float(np.mean(g_patch[outer_mask])))
        diff_sat = abs(float(np.mean(s_patch[inner_mask])) - float(np.mean(s_patch[outer_mask])))
        diff_lab = abs(float(np.mean(b_patch[inner_mask])) - float(np.mean(b_patch[outer_mask])))

        # Gri, Doygunluk ve LAB kanallarındaki en güçlü ayrımı al
        region_contrast = max(diff_gray, diff_sat * 1.3, diff_lab * 1.5)

    # 3. Merkez yakınlığı bonusu
    max_dist = np.hypot(w / 2.0, h / 2.0)
    center_dist = np.hypot(cx - w / 2.0, cy - h / 2.0) / max_dist
    center_bonus = 1.0 - 0.25 * center_dist

    return (best_completeness ** 2) * (best_radial_strength + 10.0) * (region_contrast + 5.0) * circularity_prior * center_bonus


def detect_coin_circle(bgr_img: np.ndarray) -> tuple[int, int, int, np.ndarray, str]:
    """
    Gri tonlama, HSV Doygunluk ve CIELAB renk uzaylarını birlikte kullanarak
    sikke merkezini (x, y) ve yarıçapını r tespit eder.
    """
    resized = resize_keep_aspect(bgr_img, max_dim=800)
    gray = to_grayscale(resized)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)

    sat = hsv[:, :, 1]
    lab_b = lab[:, :, 2]

    smooth_gray = cv2.GaussianBlur(gray, (7, 7), 1.5)
    smooth_sat = cv2.GaussianBlur(sat, (7, 7), 1.5)
    smooth_lab_b = cv2.GaussianBlur(lab_b, (7, 7), 1.5)

    # Tüm kanalların gradyan büyüklüklerini birleştir (hem parlaklık hem renk sınırlarını yakalar)
    gx_g = cv2.Sobel(smooth_gray, cv2.CV_64F, 1, 0, ksize=3)
    gy_g = cv2.Sobel(smooth_gray, cv2.CV_64F, 0, 1, ksize=3)
    gx_s = cv2.Sobel(smooth_sat, cv2.CV_64F, 1, 0, ksize=3)
    gy_s = cv2.Sobel(smooth_sat, cv2.CV_64F, 0, 1, ksize=3)

    # Baskın gradyan yönünü koruyarak iki kanalı birleştir
    mag_g = np.hypot(gx_g, gy_g)
    mag_s = np.hypot(gx_s, gy_s) * 1.2
    use_sat = mag_s > mag_g
    grad_x = np.where(use_sat, gx_s * 1.2, gx_g)
    grad_y = np.where(use_sat, gy_s * 1.2, gy_g)

    # Aday Havuzu 1: Gri, Doygunluk ve LAB kanallarında Otsu + Morfoloji konturları
    contour_candidates: list[tuple[int, int, int, float]] = []
    for ch in (smooth_gray, smooth_sat, smooth_lab_b):
        cleaned = clean_binary_mask(apply_otsu_threshold(ch))
        contour_candidates.extend(extract_contour_candidates(cleaned))

    # Aday Havuzu 2: Gri ve Doygunluk kanallarında 3 bantlı Hough Çember adayları
    hough_candidates: list[tuple[int, int, int]] = (
        extract_multiband_hough_candidates(smooth_gray) +
        extract_multiband_hough_candidates(smooth_sat)
    )

    best_score = -1.0
    best_result = None

    for cx, cy, r, circ in contour_candidates:
        score = score_coin_candidate(
            smooth_gray, smooth_sat, smooth_lab_b, grad_x, grad_y,
            cx, cy, r, circularity_prior=circ
        )
        if score > best_score:
            best_score = score
            best_result = (cx, cy, r, f"Kontur+RenkUzayı (C={circ:.2f})")

    for cx, cy, r in hough_candidates:
        score = score_coin_candidate(
            smooth_gray, smooth_sat, smooth_lab_b, grad_x, grad_y,
            cx, cy, r, circularity_prior=0.90
        )
        if score > best_score:
            best_score = score
            best_result = (cx, cy, r, "ÇokBantlı Hough+RenkUzayı")

    h, w = smooth_gray.shape
    if best_result is not None:
        cx, cy, r, label = best_result
        final_mask = np.zeros_like(smooth_gray)
        cv2.circle(final_mask, (cx, cy), r, 255, thickness=-1)
        return cx, cy, r, final_mask, label

    fallback_r = int(min(h, w) * 0.35)
    fallback_mask = np.zeros_like(smooth_gray)
    cv2.circle(fallback_mask, (w // 2, h // 2), fallback_r, 255, thickness=-1)
    return w // 2, h // 2, fallback_r, fallback_mask, "Merkez Varsayılan"


def run_day6_circle_detection() -> None:
    """Müze ve telefon fotoğraflarında kalibre edilmiş sikke tespitini görselleştirir."""
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata dosyası bulunamadı: {METADATA_PATH}")

    df = pd.read_csv(METADATA_PATH)
    cn_rows = df[df["source"] == "corpus_nummorum"].head(2)
    phone_rows = df[df["source"] == "phone_photos"].head(2)
    selected = pd.concat([cn_rows, phone_rows], ignore_index=True)

    fig, axes = plt.subplots(len(selected), 3, figsize=(13, 3.8 * len(selected)))

    for row_idx, row in selected.iterrows():
        img_path = PROJECT_ROOT / row["relative_path"]
        bgr = cv2.imread(str(img_path))
        bgr_resized = resize_keep_aspect(bgr, max_dim=800)
        hsv_sat = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2HSV)[:, :, 1]

        cx, cy, r, final_mask, method = detect_coin_circle(bgr_resized)

        vis_rgb = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2RGB)
        cv2.circle(vis_rgb, (cx, cy), r, (0, 255, 0), thickness=3)
        cv2.circle(vis_rgb, (cx, cy), 4, (255, 0, 0), thickness=-1)

        axes[row_idx, 0].imshow(hsv_sat, cmap="gray")
        axes[row_idx, 0].set_title(f"{row['source']}\n1. HSV Doygunluk (S) Kanalı")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(final_mask, cmap="gray")
        axes[row_idx, 1].set_title("2. Üretilen Sikke Maskesi")
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(vis_rgb)
        axes[row_idx, 2].set_title(f"3. Tespit: r={r}px\n[{method}]")
        axes[row_idx, 2].axis("off")

    plt.tight_layout()
    output_dir = PROJECT_ROOT / "outputs" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "day6_coin_detection.png"
    plt.savefig(out_file, dpi=150)
    print(f"Gün 6 kalibre edilmiş sikke tespit görseli kaydedildi: {out_file}")
    plt.show()


if __name__ == "__main__":
    run_day6_circle_detection()
