from pathlib import Path
import cv2
import numpy as np

# ============================================================
# 1. KONFIGURASI FOLDER
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

FOLDER_INPUT = BASE_DIR / "Grayscale-Dataset"
FOLDER_OUTPUT = BASE_DIR / "Filtering-Dataset"

FORMAT_GAMBAR = {".jpg", ".jpeg", ".png", ".bmp"}

# Ukuran kernel filtering
KERNEL_SIZE = 3

KERNEL = np.ones(
    (KERNEL_SIZE, KERNEL_SIZE),
    dtype=np.uint8
)


# ============================================================
# 2. MEAN FILTER, GAUSSIAN FILTER, MEDIAN FILTER
#    DAN CONSERVATIVE FILTER
# ============================================================


def conservative_filter(gambar):

    # Kernel 3x3 dengan piksel tengah dikecualikan
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0

    # Menghitung nilai minimum dan maksimum
    # dari delapan piksel tetangga
    minimum = cv2.erode(gambar, kernel)
    maksimum = cv2.dilate(gambar, kernel)

    # Membatasi nilai piksel asli berdasarkan tetangganya
    hasil = np.clip(
        gambar,
        minimum,
        maksimum
    )

    return hasil.astype(np.uint8)


# ============================================================
# 3. WIENER FILTER 3x3
# ============================================================

def wiener_filter(gambar):

    gambar_float = gambar.astype(np.float64)

    # Menghitung rata-rata lokal
    mean_local = cv2.blur(
        gambar_float,
        (KERNEL_SIZE, KERNEL_SIZE)
    )

    # Menghitung rata-rata kuadrat lokal
    mean_square = cv2.blur(
        gambar_float ** 2,
        (KERNEL_SIZE, KERNEL_SIZE)
    )

    # Menghitung varians lokal
    variance_local = np.maximum(
        mean_square - mean_local ** 2,
        0
    )

    # Estimasi tingkat noise
    noise = np.mean(variance_local)

    # Menghindari pembagian dengan nol
    epsilon = 1e-10

    # Menghitung faktor Wiener
    faktor = np.maximum(
        variance_local - noise,
        0
    ) / np.maximum(
        variance_local,
        epsilon
    )

    # Menghitung hasil Wiener Filter
    hasil = mean_local + faktor * (
        gambar_float - mean_local
    )

    return np.clip(
        hasil,
        0,
        255
    ).astype(np.uint8)


# ============================================================
# 4. FUNGSI LIMA METODE FILTERING
# ============================================================

def proses_filter(gambar):

    hasil = {}

    # 1. Mean Filter 3x3
    hasil["Mean"] = cv2.blur(
        gambar,
        (KERNEL_SIZE, KERNEL_SIZE)
    )

    # 2. Gaussian Filter 3x3
    hasil["Gaussian"] = cv2.GaussianBlur(
        gambar,
        (KERNEL_SIZE, KERNEL_SIZE),
        0
    )

    # 3. Median Filter 3x3
    hasil["Median"] = cv2.medianBlur(
        gambar,
        KERNEL_SIZE
    )

    # 4. Wiener Filter 3x3
    hasil["Wiener"] = wiener_filter(gambar)

    # 5. Conservative Filter 3x3
    hasil["Conservative"] = conservative_filter(gambar)

    return hasil


# ============================================================
# 5. PROSES FILTERING SELURUH DATASET
# ============================================================

print("=" * 65)
print("PROSES FILTERING DATASET DAUN TOMAT")
print("=" * 65)

if not FOLDER_INPUT.exists():

    raise FileNotFoundError(
        f"Folder input tidak ditemukan: {FOLDER_INPUT}"
    )

nama_filter = [
    "Mean",
    "Gaussian",
    "Median",
    "Wiener",
    "Conservative"
]

total_berhasil = {
    nama: 0 for nama in nama_filter
}

total_gagal = 0

for bagian in ["Training", "Testing"]:

    folder_bagian = FOLDER_INPUT / bagian

    if not folder_bagian.exists():

        print(
            f"Folder tidak ditemukan: {folder_bagian}"
        )

        continue

    for folder_kelas in sorted(folder_bagian.iterdir()):

        if not folder_kelas.is_dir():
            continue

        # Membuat folder keluaran setiap metode
        for nama in nama_filter:

            folder_output = (
                FOLDER_OUTPUT
                / nama
                / bagian
                / folder_kelas.name
            )

            folder_output.mkdir(
                parents=True,
                exist_ok=True
            )

        berhasil_per_metode = {
            nama: 0 for nama in nama_filter
        }

        gagal_per_metode = {
            nama: 0 for nama in nama_filter
        }

        for file_gambar in folder_kelas.iterdir():

            if file_gambar.suffix.lower() not in FORMAT_GAMBAR:
                continue

            gambar = cv2.imread(
                str(file_gambar),
                cv2.IMREAD_GRAYSCALE
            )

            if gambar is None:

                total_gagal += 1
                continue

            # Menjalankan lima metode filtering
            hasil_filter = proses_filter(gambar)

            # Menyimpan hasil setiap metode
            for nama, hasil in hasil_filter.items():

                lokasi_output = (
                    FOLDER_OUTPUT
                    / nama
                    / bagian
                    / folder_kelas.name
                    / file_gambar.name
                )

                if cv2.imwrite(
                    str(lokasi_output),
                    hasil
                ):

                    berhasil_per_metode[nama] += 1
                    total_berhasil[nama] += 1

                else:

                    gagal_per_metode[nama] += 1
                    total_gagal += 1

        # Menampilkan hasil setiap kelas
        print(f"\n{bagian} - {folder_kelas.name}")

        for nama in nama_filter:

            print(
                f"{nama:15}: "
                f"{berhasil_per_metode[nama]} berhasil, "
                f"{gagal_per_metode[nama]} gagal"
            )


# ============================================================
# 6. RINGKASAN HASIL FILTERING
# ============================================================

print("\n" + "=" * 65)
print("RINGKASAN HASIL FILTERING")
print("=" * 65)

for nama in nama_filter:

    print(
        f"{nama:15}: "
        f"{total_berhasil[nama]} gambar berhasil"
    )

print("-" * 65)

jumlah_seluruh_output = sum(
    total_berhasil.values()
)

print(f"TOTAL OUTPUT    : {jumlah_seluruh_output}")
print(f"TOTAL GAGAL     : {total_gagal}")
print(
    f"UKURAN KERNEL   : "
    f"{KERNEL_SIZE} x {KERNEL_SIZE}"
)

print("=" * 65)
print("PROSES FILTERING SELESAI")
print("=" * 65)
