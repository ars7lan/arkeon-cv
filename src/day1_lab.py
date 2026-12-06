from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Betik hangi dizinden çalıştırılırsa çalıştırılsın proje kök dizinini (arkeon-cv) bulur
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def verify_opencv_modules() -> None:
    """OpenCV sürümünü ve projede kullanılacak algoritmaların aktifliğini doğrular."""
    print(f"OpenCV Sürümü: {cv2.__version__}")
    sift = cv2.SIFT_create()
    orb = cv2.ORB_create()
    akaze = cv2.AKAZE_create()
    print("SIFT, ORB ve AKAZE modülleri başarıyla yüklendi.\n")


def create_synthetic_coin(size: int = 400) -> np.ndarray:
    """Test amaçlı gürültülü ve kabartmalı 400x400 BGR sikke görüntüsü üretir."""
    # Koyu gri arka plan matrisi (Yükseklik, Genişlik, 3 Kanal)
    img = np.full((size, size, 3), 45, dtype=np.uint8)

    center = (size // 2, size // 2)
    radius = 140

    # Bronz/altın tonlarında sikke gövdesi (BGR formatında)
    cv2.circle(img, center, radius, (60, 145, 185), thickness=-1)
    # Dış kontur çerçevesi
    cv2.circle(img, center, radius - 10, (40, 110, 150), thickness=3)
    # Sikke üzerindeki kabartmayı simüle eden şekil ve yazıt
    cv2.putText(img, "ARKEON", (125, 195), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (30, 85, 120), 3)
    cv2.putText(img, "ROMA", (150, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 85, 120), 2)

    # Gerçek kamera sensör gürültüsü ekle (Gaussian noise)
    noise = np.random.normal(0, 12, img.shape).astype(np.int16)
    noisy_img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return noisy_img


def analyze_matrix(coin_bgr: np.ndarray) -> None:
    """NumPy matris dilimleme, renk uzayı dönüşümü ve ikili maskeleme pratiği."""
    # 1. Matris özelliklerini incele
    height, width, channels = coin_bgr.shape
    print(f"Görüntü Boyutu: {width}x{height} piksel | Kanal Sayısı: {channels} | Veri Tipi: {coin_bgr.dtype}")

    # 2. Gri tonlamaya çevir (3 kanaldan 1 kanala düşüş)
    coin_gray: np.ndarray = cv2.cvtColor(coin_bgr, cv2.COLOR_BGR2GRAY)
    print(f"Gri Görüntü Boyutu: {coin_gray.shape} | Min Parlaklık: {coin_gray.min()}, Max: {coin_gray.max()}")

    # 3. NumPy Slicing (Dilimleme) ile sadece sikkenin bulunduğu merkezi kırp
    # DİKKAT: [y_baslangic:y_bitis, x_baslangic:x_bitis]
    cropped_coin: np.ndarray = coin_gray[50:350, 50:350]

    # 4. Vektörel koşul ile basit ikili (binary) maske oluştur (for döngüsü olmadan!)
    binary_mask: np.ndarray = (cropped_coin > 80).astype(np.uint8) * 255

    # 5. Matplotlib ile yan yana görselleştir (BGR -> RGB dönüşümüyle)
    coin_rgb = cv2.cvtColor(coin_bgr, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(coin_rgb)
    axes[0].set_title("1. Ham Sikke (RGB)")
    axes[0].axis("off")

    axes[1].imshow(cropped_coin, cmap="gray")
    axes[1].set_title("2. Kırpılmış Gri Matris")
    axes[1].axis("off")

    axes[2].imshow(binary_mask, cmap="gray")
    axes[2].set_title("3. İkili Maske (Piksel > 80)")
    axes[2].axis("off")

    plt.tight_layout()

    # Çıktı klasörü yoksa oluştur ve görseli kaydet
    output_dir = PROJECT_ROOT / "outputs" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "day1_test.png"

    plt.savefig(output_path, dpi=150)
    print(f"Görsel kaydedildi: {output_path}")
    plt.show()


if __name__ == "__main__":
    verify_opencv_modules()
    sample_coin = create_synthetic_coin()
    analyze_matrix(sample_coin)
