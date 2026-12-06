from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from src.preprocessing import resize_keep_aspect, to_grayscale, apply_clahe, apply_bilateral_filter
    from src.segmentation import detect_coin_circle
except ImportError:
    from preprocessing import resize_keep_aspect, to_grayscale, apply_clahe, apply_bilateral_filter
    from segmentation import detect_coin_circle

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA_PATH = PROJECT_ROOT / "data" / "metadata.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MASKS_DIR = PROJECT_ROOT / "data" / "masks"
PROCESSED_METADATA_PATH = PROJECT_ROOT / "data" / "processed_metadata.csv"


def segment_and_normalize_coin(
    bgr_img: np.ndarray,
    target_size: int = 299,
    margin_ratio: float = 1.03
) -> dict:
    """
    Sikkeyi tespit eder, arka planı sıfırlar, kare kadraja kırpar ve 299x299 boyutuna getirir.
    Hem renkli (BGR) hem de ön işlenmiş (CLAHE + Bilateral) gri çıktıları döndürür.
    """
    resized = resize_keep_aspect(bgr_img, max_dim=800)
    cx, cy, r, _, method = detect_coin_circle(resized)

    # Kenarların kesilmemesi için %3 güvenlik payı ekle
    pad_r = max(10, int(round(r * margin_ratio)))

    # 1. Dairesel maske oluştur ve arka planı tamamen sıfırla (0)
    circle_mask = np.zeros(resized.shape[:2], dtype=np.uint8)
    cv2.circle(circle_mask, (cx, cy), pad_r, 255, thickness=-1)
    masked_bgr = cv2.bitwise_and(resized, resized, mask=circle_mask)

    # 2. Sikke kenara yakınsa taşma olmaması için siyah çerçeve (padding) ekleyip kare kırp
    padded_bgr = cv2.copyMakeBorder(
        masked_bgr, pad_r, pad_r, pad_r, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    ncx, ncy = cx + pad_r, cy + pad_r
    cropped_bgr = padded_bgr[ncy - pad_r : ncy + pad_r, ncx - pad_r : ncx + pad_r]

    # 3. 299x299 standart çözünürlüğe ölçekle
    norm_bgr = cv2.resize(cropped_bgr, (target_size, target_size), interpolation=cv2.INTER_AREA)

    # 4. Öznitelik çıkarımı için iyileştirilmiş (CLAHE + Bilateral) sürümü üret
    norm_gray = to_grayscale(norm_bgr)
    clahe_gray = apply_clahe(norm_gray, clip_limit=2.5, tile_grid_size=(8, 8))
    enhanced_gray = apply_bilateral_filter(clahe_gray, diameter=7, sigma_color=50.0, sigma_space=50.0)

    # CLAHE'nin siyah arka planda üretebileceği gürültüyü temizlemek için maskeyi tekrar uygula
    norm_mask = np.zeros((target_size, target_size), dtype=np.uint8)
    cv2.circle(norm_mask, (target_size // 2, target_size // 2), (target_size // 2) - 2, 255, thickness=-1)
    enhanced_gray = cv2.bitwise_and(enhanced_gray, enhanced_gray, mask=norm_mask)

    return {
        "cx": cx,
        "cy": cy,
        "radius": r,
        "method": method,
        "resized_shape": resized.shape[:2],
        "norm_bgr": norm_bgr,
        "enhanced_gray": enhanced_gray,
    }


def run_batch_normalization() -> pd.DataFrame:
    """Tüm veri setindeki görüntüleri bölütleyip data/processed/ altına kaydeder."""
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata bulunamadı: {METADATA_PATH}")

    df = pd.read_csv(METADATA_PATH)
    processed_records = []

    print("Tüm veri seti bölütleniyor ve 299x299 boyutuna normalleştiriliyor...")
    for _, row in df.iterrows():
        src_path = PROJECT_ROOT / row["relative_path"]
        bgr = cv2.imread(str(src_path))
        if bgr is None:
            continue

        res = segment_and_normalize_coin(bgr, target_size=299)

        # Çıktı klasörlerini oluştur
        color_out_dir = PROCESSED_DIR / "color" / row["source"] / str(row["class_id"])
        enh_out_dir = PROCESSED_DIR / "enhanced" / row["source"] / str(row["class_id"])
        color_out_dir.mkdir(parents=True, exist_ok=True)
        enh_out_dir.mkdir(parents=True, exist_ok=True)

        stem = Path(row["filename"]).stem
        color_out_path = color_out_dir / f"{stem}.png"
        enh_out_path = enh_out_dir / f"{stem}.png"

        cv2.imwrite(str(color_out_path), res["norm_bgr"])
        cv2.imwrite(str(enh_out_path), res["enhanced_gray"])

        rec = row.to_dict()
        rec["cx"] = res["cx"]
        rec["cy"] = res["cy"]
        rec["radius"] = res["radius"]
        rec["detection_method"] = res["method"]
        rec["processed_color_path"] = color_out_path.relative_to(PROJECT_ROOT).as_posix()
        rec["processed_enhanced_path"] = enh_out_path.relative_to(PROJECT_ROOT).as_posix()
        processed_records.append(rec)

    proc_df = pd.DataFrame(processed_records)
    proc_df.to_csv(PROCESSED_METADATA_PATH, index=False, encoding="utf-8")
    print(f"Tamamlandı! {len(proc_df)} görüntü işlendi -> {PROCESSED_METADATA_PATH}\n")
    return proc_df


def save_phone_detection_overview(proc_df: pd.DataFrame) -> None:
    """Tüm telefon fotoğraflarının tespit ve 299x299 kırpma sonuçlarını tek tabloda görselleştirir."""
    phone_df = proc_df[proc_df["source"] == "phone_photos"].reset_index(drop=True)
    n = len(phone_df)
    if n == 0:
        return

    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.5 * rows))
    axes = np.atleast_2d(axes)

    for idx, row in phone_df.iterrows():
        r_idx, c_idx = divmod(idx, cols)
        norm_img = cv2.imread(str(PROJECT_ROOT / row["processed_color_path"]))
        norm_rgb = cv2.cvtColor(norm_img, cv2.COLOR_BGR2RGB)
        axes[r_idx, c_idx].imshow(norm_rgb)
        axes[r_idx, c_idx].set_title(f"{row['class_id']} ({row['side']})\nr={row['radius']}px", fontsize=9)
        axes[r_idx, c_idx].axis("off")

    for idx in range(n, rows * cols):
        r_idx, c_idx = divmod(idx, cols)
        axes[r_idx, c_idx].axis("off")

    plt.tight_layout()
    out_file = PROJECT_ROOT / "outputs" / "figures" / "day7_phone_normalized_grid.png"
    plt.savefig(out_file, dpi=150)
    print(f"Telefon fotoğrafları 299x299 özeti kaydedildi: {out_file}")
    plt.show()


def compute_mask_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """İki ikili maske arasındaki Intersection over Union (IoU) değerini hesaplar."""
    pred_bool = pred_mask > 127
    gt_bool = gt_mask > 127
    intersection = np.logical_and(pred_bool, gt_bool).sum()
    union = np.logical_or(pred_bool, gt_bool).sum()
    if union == 0:
        return 0.0
    return float(intersection) / float(union)


def annotate_and_evaluate_iou(proc_df: pd.DataFrame) -> None:
    """
    Telefon fotoğrafları için hızlı 2-tıklamalı (Merkez + Kenar) referans maske aracı
    ve Hedef H2 (Tespit Oranı >= %95, Ortalama IoU >= 0.90) değerlendirmesi.
    """
    MASKS_DIR.mkdir(parents=True, exist_ok=True)
    phone_df = proc_df[proc_df["source"] == "phone_photos"].reset_index(drop=True)

    iou_scores = []
    detected_count = 0

    print("\n" + "=" * 60)
    print("HEDEF H2 DOĞRULAMA: REFERANS MASKE VE IoU HESABI")
    print("KULLANIM: Açılan pencerede önce SİKKE MERKEZİNE, sonra SİKKE KENARINA")
    print("tıklayın. Çember doğruysa SPACE (veya ENTER) tuşuna basın, sıfırlamak için 'r'.")
    print("=" * 60)

    for idx, row in phone_df.iterrows():
        src_path = PROJECT_ROOT / row["relative_path"]
        bgr = cv2.imread(str(src_path))
        resized = resize_keep_aspect(bgr, max_dim=800)
        h, w = resized.shape[:2]

        mask_filename = f"{row['class_id']}_{Path(row['filename']).stem}_mask.png"
        gt_mask_path = MASKS_DIR / mask_filename

        # Eğer maske daha önce çizildiyse tekrar sorma, doğrudan diskten oku
        if gt_mask_path.exists():
            gt_mask = cv2.imread(str(gt_mask_path), cv2.IMREAD_GRAYSCALE)
        else:
            clicks: list[tuple[int, int]] = []
            win_name = f"[{idx + 1}/{len(phone_df)}] 1. Merkez -> 2. Kenar Tikla | SPACE: Onayla | R: Sifirla"

            def mouse_cb(event, x, y, flags, param):
                if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2:
                    clicks.append((x, y))

            cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(win_name, mouse_cb)

            while True:
                canvas = resized.copy()
                if len(clicks) >= 1:
                    cv2.circle(canvas, clicks[0], 5, (0, 0, 255), -1)
                if len(clicks) == 2:
                    gt_r = int(round(np.hypot(clicks[1][0] - clicks[0][0], clicks[1][1] - clicks[0][1])))
                    cv2.circle(canvas, clicks[0], gt_r, (255, 0, 0), 2)

                cv2.imshow(win_name, canvas)
                key = cv2.waitKey(20) & 0xFF

                if key == ord("r"):
                    clicks.clear()
                elif key in (13, 32) and len(clicks) == 2:  # ENTER veya SPACE
                    break

            cv2.destroyWindow(win_name)
            cv2.waitKey(1)

            gt_cx, gt_cy = clicks[0]
            gt_r = int(round(np.hypot(clicks[1][0] - gt_cx, clicks[1][1] - gt_cy)))
            gt_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(gt_mask, (gt_cx, gt_cy), gt_r, 255, thickness=-1)
            cv2.imwrite(str(gt_mask_path), gt_mask)

        # Algoritmanın tahmin ettiği maske
        pred_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(pred_mask, (int(row["cx"]), int(row["cy"])), int(row["radius"]), 255, thickness=-1)

        iou = compute_mask_iou(pred_mask, gt_mask)
        iou_scores.append(iou)
        if iou >= 0.50:
            detected_count += 1

        print(f"  {row['class_id']}/{row['filename']} -> IoU: {iou:.4f}")

    detection_rate = (detected_count / len(phone_df)) * 100.0
    mean_iou = float(np.mean(iou_scores))

    print("\n" + "=" * 60)
    print(f"HEDEF H2 SONUÇ RAPORU ({len(phone_df)} Telefon Fotoğrafı)")
    print(f"  - Sikke Tespit Oranı : %{detection_rate:.1f}  (Hedef: >= %95.0)")
    print(f"  - Ortalama IoU Skoru : {mean_iou:.4f} (Hedef: >= 0.9000)")
    print("=" * 60)


if __name__ == "__main__":
    processed_df = run_batch_normalization()
    save_phone_detection_overview(processed_df)
    annotate_and_evaluate_iou(processed_df)