from __future__ import annotations

import re
from pathlib import Path
import cv2
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
METADATA_PATH = PROJECT_ROOT / "data" / "metadata.csv"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def detect_coin_side(file_path: Path) -> str:
    """Dosya adı ve üst klasör bilgisinden ön (obverse) veya arka (reverse) yüzü tespit eder."""
    stem_lower = file_path.stem.lower()
    full_lower = file_path.as_posix().lower()

    if (
        stem_lower.endswith(("_o", "_obv", "-o", "-obv", "_on", "-on"))
        or "obverse" in full_lower
        or "on_" in stem_lower
    ):
        return "obverse"

    if (
        stem_lower.endswith(("_r", "_rev", "-r", "-rev", "_arka", "-arka"))
        or "reverse" in full_lower
        or "arka_" in stem_lower
    ):
        return "reverse"

    return "unknown"


def extract_specimen_id(file_path: Path, source_name: str) -> str:
    """Aynı sikkenin ön ve arka yüzünü eşlemek için ortak bir sikke kimliği üretir."""
    stem_lower = file_path.stem.lower()
    if source_name == "corpus_nummorum":
        m = re.search(r"(cn_coin_\d+)", stem_lower)
        if m:
            return m.group(1)

    cleaned = re.sub(r"(_|-)(obverse|reverse|obv|rev|on|arka|o|r)$", "", stem_lower)
    cleaned = re.sub(r"^(obverse|reverse|obv|rev|on|arka)(_|-)", "", cleaned)
    return cleaned or stem_lower


def scan_dataset_source(source_dir: Path, source_name: str) -> list[dict]:
    """Kaynak klasöründeki tüm sınıf klasörlerini ve içindeki görüntüleri tarar."""
    records: list[dict] = []
    if not source_dir.exists():
        print(f"[UYARI] Klasör bulunamadı: {source_dir}")
        return records

    class_dirs = sorted([d for d in source_dir.iterdir() if d.is_dir()])

    for class_dir in class_dirs:
        class_id = class_dir.name
        all_files = sorted([f for f in class_dir.rglob("*") if f.is_file()])

        for file_path in all_files:
            if file_path.name.startswith("."):
                continue

            name_lower = file_path.name.lower()
            if "platzhalter" in name_lower or "placeholder" in name_lower:
                print(f"[ATLANDI - Yer tutucu] {file_path.name}")
                continue

            suffix = file_path.suffix.lower()
            if suffix == ".heic":
                print(f"[UYARI] HEIC formatı OpenCV tarafından okunamaz, JPG'ye çevirin: {file_path.name}")
                continue

            if suffix not in VALID_EXTENSIONS:
                continue

            img = cv2.imread(str(file_path))
            if img is None:
                print(f"[HATA] Bozuk veya okunamayan görüntü atlandı: {file_path}")
                continue

            height, width = img.shape[:2]
            side = detect_coin_side(file_path)
            specimen_id = extract_specimen_id(file_path, source_name)
            rel_path = file_path.relative_to(PROJECT_ROOT).as_posix()

            records.append({
                "source": source_name,
                "class_id": class_id,
                "specimen_id": specimen_id,
                "filename": file_path.name,
                "side": side,
                "width": width,
                "height": height,
                "relative_path": rel_path,
                "split": "unassigned"
            })

    return records


def assign_splits(df: pd.DataFrame, test_ratio: float = 0.30, seed: int = 42) -> pd.DataFrame:
    """Her sınıfı sikke çifti (specimen_id) bazında Referans ve Test olarak böler."""
    if df.empty:
        return df

    df = df.copy()
    for (_, _), group in df.groupby(["source", "class_id"]):
        specimens = sorted(group["specimen_id"].unique().tolist())
        if len(specimens) < 2:
            df.loc[group.index, "split"] = "reference"
            continue

        ref_specs, test_specs = train_test_split(
            specimens, test_size=test_ratio, random_state=seed
        )
        ref_set = set(ref_specs)
        for idx, spec_id in zip(group.index, group["specimen_id"]):
            df.loc[idx, "split"] = "reference" if spec_id in ref_set else "test"

    return df


def build_metadata() -> None:
    """Veri setini doğrular, böler ve data/metadata.csv dosyasını üretir."""
    cn_records = scan_dataset_source(RAW_DIR / "corpus_nummorum", "corpus_nummorum")
    phone_records = scan_dataset_source(RAW_DIR / "phone_photos", "phone_photos")

    all_records = cn_records + phone_records
    if not all_records:
        print("Okunabilir görüntü bulunamadı. Klasör yollarını ve dosya uzantılarını kontrol edin.")
        return

    df = pd.DataFrame(all_records)
    df = assign_splits(df, test_ratio=0.30)

    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(METADATA_PATH, index=False, encoding="utf-8")

    print("=" * 60)
    print("ARKEON VERİ SETİ ÖZET RAPORU")
    print("=" * 60)
    for source, group in df.groupby("source"):
        num_classes = group["class_id"].nunique()
        total_imgs = len(group)
        ref_count = int((group["split"] == "reference").sum())
        test_count = int((group["split"] == "test").sum())
        side_counts = group["side"].value_counts().to_dict()
        min_per_class = int(group.groupby("class_id").size().min())

        print(f"Kaynak: {source}")
        print(f"  - Sınıf Sayısı       : {num_classes}")
        print(f"  - Toplam Görüntü     : {total_imgs} (Referans: {ref_count} | Test: {test_count})")
        print(f"  - Sınıf Başı Minimum : {min_per_class} görüntü")
        print(f"  - Yüz Dağılımı       : {side_counts}")
    print("=" * 60)
    print(f"Envanter kaydedildi: {METADATA_PATH}")


if __name__ == "__main__":
    build_metadata()
