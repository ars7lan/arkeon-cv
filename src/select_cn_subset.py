from __future__ import annotations

import argparse
import re
import shutil
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TARGET_CN_DIR = RAW_DIR / "corpus_nummorum"
STAGING_CN_DIR = RAW_DIR / "corpus_nummorum_staging"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Hedef: En az 20 tür x en az 10 foto (güven payıyla 22 tür x 6 sikke çifti = 264 foto)
TARGET_CLASSES = 22
TARGET_PAIRS_PER_CLASS = 6
MIN_PAIRS_PER_CLASS = 5  # 5 çift = 5 ön + 5 arka = 10 görüntü


def parse_cn_filename(filename: str) -> Optional[Tuple[str, str, str]]:
    """Dosya adından (tür_id, sikke_id, yüz) bilgisini çıkarır; yer tutucuları eler."""
    low = filename.lower()
    if "platzhalter" in low or "placeholder" in low:
        return None

    p = Path(filename)
    if p.suffix.lower() not in VALID_EXTENSIONS or p.name.startswith("."):
        return None

    m_type = re.search(r"cn_type_(\d+)", low)
    if not m_type:
        return None

    stem = p.stem.lower()
    if stem.endswith(("_obv", "-obv", "_obverse")):
        side = "obv"
    elif stem.endswith(("_rev", "-rev", "_reverse")):
        side = "rev"
    else:
        return None

    m_coin = re.search(r"(cn_coin_\d+)", low)
    coin_id = m_coin.group(1) if m_coin else re.sub(r"(_|-)(obv|rev|obverse|reverse)$", "", stem)
    return m_type.group(1), coin_id, side


def is_valid_image_bytes(data: bytes) -> bool:
    """Bozuk, çok küçük veya tek renk (gizli yer tutucu) görselleri eler."""
    arr = np.frombuffer(data, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return False
    h, w = gray.shape[:2]
    if min(h, w) < 100:
        return False
    return float(np.std(gray)) >= 10.0


def find_default_source() -> Optional[Path]:
    """~/Downloads içinde Corpus Nummorum arşivi veya klasörünü arar."""
    search_roots = [Path.home() / "Downloads", PROJECT_ROOT.parent]
    keywords = ("corpus", "nummorum", "cn_coin", "zenodo", "10033993", "coins")
    candidates: List[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        for item in root.iterdir():
            name_low = item.name.lower()
            if any(k in name_low for k in keywords) and item.name != PROJECT_ROOT.name:
                if item.is_dir() or item.suffix.lower() == ".zip":
                    candidates.append(item)
    return sorted(candidates, key=lambda x: x.stat().st_mtime, reverse=True)[0] if candidates else None


def get_existing_classes() -> set:
    if not TARGET_CN_DIR.exists():
        return set()
    return {d.name for d in TARGET_CN_DIR.iterdir() if d.is_dir()}


def run_selection(source_path: Path) -> None:
    if not source_path.exists():
        raise FileNotFoundError(f"Kaynak bulunamadı: {source_path}")

    print(f"Kaynak taranıyor: {source_path}")
    existing_classes = get_existing_classes()
    is_zip = source_path.is_file() and source_path.suffix.lower() == ".zip"

    # type_id -> coin_id -> {"obv": entry, "rev": entry}
    catalog: Dict[str, Dict[str, Dict[str, object]]] = defaultdict(lambda: defaultdict(dict))
    skipped_placeholders = 0

    zf = zipfile.ZipFile(source_path, "r") if is_zip else None
    try:
        if is_zip and zf is not None:
            for info in zf.infolist():
                if info.is_dir() or "__MACOSX" in info.filename:
                    continue
                fname = Path(info.filename).name
                if "platzhalter" in fname.lower() or "placeholder" in fname.lower():
                    skipped_placeholders += 1
                    continue
                parsed = parse_cn_filename(fname)
                if parsed is None:
                    continue
                type_id, coin_id, side = parsed
                # Orijinal fotoğraf (_o_) varsa onu tercih et
                if side not in catalog[type_id][coin_id] or "_o_" in fname.lower():
                    catalog[type_id][coin_id][side] = info.filename
        else:
            for fpath in source_path.rglob("*"):
                if not fpath.is_file():
                    continue
                if "platzhalter" in fpath.name.lower() or "placeholder" in fpath.name.lower():
                    skipped_placeholders += 1
                    continue
                parsed = parse_cn_filename(fpath.name)
                if parsed is None:
                    continue
                type_id, coin_id, side = parsed
                if side not in catalog[type_id][coin_id] or "_o_" in fpath.name.lower():
                    catalog[type_id][coin_id][side] = fpath

        # Sadece ön + arka yüzü tam olan çiftleri tut
        eligible: List[Tuple[bool, int, str, List[Tuple[str, object, object]]]] = []
        for type_id, coins in catalog.items():
            pairs = [
                (coin_id, sides["obv"], sides["rev"])
                for coin_id, sides in sorted(coins.items())
                if "obv" in sides and "rev" in sides
            ]
            if len(pairs) >= MIN_PAIRS_PER_CLASS:
                in_existing = type_id in existing_classes
                eligible.append((in_existing, len(pairs), type_id, pairs))

        # Önce mevcut 17 türden yeterli olanları al, sonra en çok çifti olanları sırala
        eligible.sort(key=lambda x: (x[0], x[1]), reverse=True)
        print(f"Atlanan Platzhalter/placeholder dosyası: {skipped_placeholders}")
        print(f"En az {MIN_PAIRS_PER_CLASS} tam ön+arka çifti bulunan tür sayısı: {len(eligible)}")

        if len(eligible) < 20:
            raise RuntimeError(
                f"Yeterli tür bulunamadı ({len(eligible)} < 20). Arşiv yolunu veya içeriğini kontrol et."
            )

        if STAGING_CN_DIR.exists():
            shutil.rmtree(STAGING_CN_DIR)
        STAGING_CN_DIR.mkdir(parents=True, exist_ok=True)

        def read_bytes(entry: object) -> bytes:
            if is_zip and zf is not None:
                return zf.read(str(entry))
            return Path(str(entry)).read_bytes()

        def entry_name(entry: object) -> str:
            return Path(str(entry)).name

        selected_count = 0
        total_images = 0

        for _, _, type_id, pairs in eligible:
            if selected_count >= TARGET_CLASSES:
                break

            kept_pairs: List[Tuple[str, bytes, str, bytes]] = []
            for _, obv_entry, rev_entry in pairs:
                if len(kept_pairs) >= TARGET_PAIRS_PER_CLASS:
                    break
                obv_bytes = read_bytes(obv_entry)
                rev_bytes = read_bytes(rev_entry)
                if is_valid_image_bytes(obv_bytes) and is_valid_image_bytes(rev_bytes):
                    kept_pairs.append((entry_name(obv_entry), obv_bytes, entry_name(rev_entry), rev_bytes))

            if len(kept_pairs) >= MIN_PAIRS_PER_CLASS:
                class_dir = STAGING_CN_DIR / type_id
                class_dir.mkdir(parents=True, exist_ok=True)
                for obv_name, obv_bytes, rev_name, rev_bytes in kept_pairs:
                    (class_dir / obv_name).write_bytes(obv_bytes)
                    (class_dir / rev_name).write_bytes(rev_bytes)
                    total_images += 2
                selected_count += 1
                print(f"  [SEÇİLDİ] Tür {type_id}: {len(kept_pairs)} sikke çifti ({len(kept_pairs) * 2} görüntü)")

        if selected_count < 20:
            shutil.rmtree(STAGING_CN_DIR, ignore_errors=True)
            raise RuntimeError(
                f"Görsel doğrulaması sonrası sadece {selected_count} tür kaldı (< 20). Eski klasöre dokunulmadı."
            )

        # Eski 54 görüntülük klasörü silmek yerine yedekle
        if TARGET_CN_DIR.exists():
            backup_name = "corpus_nummorum_yedek_54"
            backup_dir = RAW_DIR / backup_name
            if backup_dir.exists():
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_dir = RAW_DIR / f"corpus_nummorum_yedek_{stamp}"
            shutil.move(str(TARGET_CN_DIR), str(backup_dir))
            print(f"Eski klasör güvenle yedeklendi -> {backup_dir}")

        shutil.move(str(STAGING_CN_DIR), str(TARGET_CN_DIR))
        print("=" * 60)
        print(f"TAMAMLANDI: {selected_count} tür, toplam {total_images} temiz görüntü -> {TARGET_CN_DIR}")
        print("=" * 60)
    finally:
        if zf is not None:
            zf.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Corpus Nummorum içinden 20+ tür x 10+ görüntü seçer.")
    parser.add_argument("--source", type=str, default=None, help="Arşiv (.zip) veya klasör yolu")
    args = parser.parse_args()

    src = Path(args.source).expanduser() if args.source else find_default_source()
    if src is None:
        raise FileNotFoundError(
            "~/Downloads içinde Corpus Nummorum arşivi bulunamadı.\n"
            "Çözüm: Zenodo indirmesi bitince şu komutla yolu ver:\n"
            "python src/select_cn_subset.py --source ~/Downloads/INEN_DOSYA_ADI"
        )
    run_selection(src)


if __name__ == "__main__":
    main()
