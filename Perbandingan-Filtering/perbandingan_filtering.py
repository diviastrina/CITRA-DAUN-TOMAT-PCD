from pathlib import Path
import cv2
import matplotlib.pyplot as plt

# ============================================================
# 1. KONFIGURASI FOLDER
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

FOLDER_ASLI = BASE_DIR / "Grayscale-Dataset" / "Training"
FOLDER_FILTER = BASE_DIR / "Filtering-Dataset"

FOLDER_OUTPUT = BASE_DIR / "Perbandingan-Filtering"
FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)

FORMAT_GAMBAR = {".jpg", ".jpeg", ".png", ".bmp"}

# Metode filtering
METODE = [
    "Mean",
    "Gaussian",
    "Median",
    "Wiener",
    "Conservative"
]

# Empat kelas dataset
KELAS = [
    "Bacterial_Spot",
    "Early_Blight",
    "Late_Blight",
    "Leaf_Mold"
]

# ============================================================
# 2. PENGATURAN TAMPILAN
# ============================================================

KOLOM = [
    "Grayscale Asli",
    "Mean Filter 3x3",
    "Gaussian Filter 3x3",
    "Median Filter 3x3",
    "Wiener Filter 3x3",
    "Conservative Filter 3x3"
]

print("=" * 70)
print("PEMBUATAN PERBANDINGAN HASIL FILTERING")
print("=" * 70)

# Menyiapkan gambar perbandingan
fig, axes = plt.subplots(
    len(KELAS),
    6,
    figsize=(20, 14)
)

fig.suptitle(
    "PERBANDINGAN HASIL METODE FILTERING CITRA DAUN TOMAT",
    fontsize=16,
    fontweight="bold"
)

total_kelas = 0

# ============================================================
# 3. MEMPROSES SETIAP KELAS
# ============================================================

for indeks, nama_kelas in enumerate(KELAS):

    folder_asli = FOLDER_ASLI / nama_kelas

    if not folder_asli.exists():
        print(f"Folder tidak ditemukan: {folder_asli}")
        continue

    daftar_gambar = sorted([
        file for file in folder_asli.iterdir()
        if file.suffix.lower() in FORMAT_GAMBAR
    ])

    if not daftar_gambar:
        print(f"Tidak ada gambar: {nama_kelas}")
        continue

    # Mengambil satu gambar sampel dari Training
    file_sampel = daftar_gambar[0]

    gambar_asli = cv2.imread(
        str(file_sampel),
        cv2.IMREAD_GRAYSCALE
    )

    if gambar_asli is None:
        print(f"Gagal membaca: {file_sampel.name}")
        continue

    # Kolom pertama: gambar grayscale asli
    daftar_hasil = [gambar_asli]

    # Kolom berikutnya: lima hasil filtering
    for metode in METODE:

        lokasi_filter = (
            FOLDER_FILTER
            / metode
            / "Training"
            / nama_kelas
            / file_sampel.name
        )

        if not lokasi_filter.exists():
            raise FileNotFoundError(
                f"Hasil {metode} tidak ditemukan: "
                f"{lokasi_filter}"
            )

        gambar_filter = cv2.imread(
            str(lokasi_filter),
            cv2.IMREAD_GRAYSCALE
        )

        if gambar_filter is None:
            raise ValueError(
                f"Gagal membaca hasil {metode}: "
                f"{lokasi_filter}"
            )

        daftar_hasil.append(gambar_filter)

    # Menampilkan enam gambar pada baris kelas
    for kolom, gambar in enumerate(daftar_hasil):

        axes[indeks, kolom].imshow(
            gambar,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[indeks, kolom].axis("off")

        if indeks == 0:
            axes[indeks, kolom].set_title(
                KOLOM[kolom],
                fontsize=10,
                fontweight="bold"
            )

    # Nama kelas di sisi kiri
    axes[indeks, 0].set_ylabel(
        nama_kelas.replace("_", " "),
        fontsize=11,
        fontweight="bold",
        labelpad=12
    )

    total_kelas += 1

    print(
        f"{nama_kelas}: berhasil dibandingkan "
        f"menggunakan {file_sampel.name}"
    )

# ============================================================
# 4. MENYIMPAN HASIL PERBANDINGAN
# ============================================================

plt.tight_layout(rect=[0, 0, 1, 0.95])

lokasi_output = (
    FOLDER_OUTPUT / "Perbandingan_Semua_Metode.png"
)

plt.savefig(
    lokasi_output,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ============================================================
# 5. RINGKASAN
# ============================================================

print("\n" + "=" * 70)
print("HASIL PERBANDINGAN FILTERING")
print("=" * 70)

print(f"Jumlah kelas dibandingkan : {total_kelas}")
print(f"Jumlah metode filtering   : {len(METODE)}")
print(f"Jumlah kolom               : {len(KOLOM)}")
print(f"Total gambar ditampilkan   : {total_kelas * len(KOLOM)}")
print(f"Lokasi hasil               : {lokasi_output}")

print("=" * 70)
print("PERBANDINGAN SELESAI")
print("=" * 70)
