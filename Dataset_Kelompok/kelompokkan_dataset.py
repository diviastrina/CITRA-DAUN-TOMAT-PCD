
import shutil
from pathlib import Path

# ==========================================
# 1. PENGATURAN FOLDER
# ==========================================

folder_asli = Path("Dataset")
folder_output = Path("Dataset_Kelompok")

# ==========================================
# 2. PEMETAAN LABEL MC-UNet
# ==========================================

label_penyakit = {
    "Bacterial_Spot": [
        "GCREC_Bact.Sp",
        "UF.GRC_BS_Lab"
    ],

    "Late_Blight": [
        "GHLB2ES",
        "GHLB_PS",
        "GHLB2",
        "GHLB",
        "RS_Late.B"
    ],

    "Early_Blight": [
        "RS_Erly.B"
    ],

    "Leaf_Mold": [
        "Crnl_L.Mold"
    ]
}

# ==========================================
# 3. EKSTENSI GAMBAR
# ==========================================

ekstensi_gambar = [
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff"
]

# ==========================================
# 4. VALIDASI DATASET
# ==========================================

if not folder_asli.exists():
    raise FileNotFoundError(
        f"Folder sumber tidak ditemukan: {folder_asli}"
    )

if not folder_asli.is_dir():
    raise NotADirectoryError(
        f"Lokasi sumber bukan folder: {folder_asli}"
    )

# ==========================================
# 5. MEMBUAT FOLDER KELAS
# ==========================================

for kelas in label_penyakit:
    (folder_output / kelas).mkdir(
        parents=True,
        exist_ok=True
    )

# ==========================================
# 6. PROSES PENGELOMPOKAN DATASET
# ==========================================

jumlah_berhasil = {
    kelas: 0 for kelas in label_penyakit
}

tidak_dikenali = []

# Mengurutkan kode dari yang paling panjang
# agar kode yang lebih spesifik diperiksa dahulu.

daftar_kode = []

for kelas, kode_list in label_penyakit.items():
    for kode in kode_list:
        daftar_kode.append((kelas, kode.lower()))

daftar_kode.sort(
    key=lambda item: len(item[1]),
    reverse=True
)

# Membaca seluruh file dalam folder Dataset

for file in folder_asli.rglob("*"):

    # Memastikan file merupakan file gambar
    if not file.is_file():
        continue

    if file.suffix.lower() not in ekstensi_gambar:
        continue

    nama_file = file.stem.lower()

    kelas_ditemukan = None

    # Mencari kode penyakit pada nama file
    for kelas, kode in daftar_kode:

        if kode in nama_file:
            kelas_ditemukan = kelas
            break

    # Jika kelas ditemukan, salin file
    if kelas_ditemukan:

        tujuan = (
            folder_output /
            kelas_ditemukan /
            file.name
        )

        shutil.copy2(file, tujuan)

        jumlah_berhasil[kelas_ditemukan] += 1

    else:
        tidak_dikenali.append(file.name)

# ==========================================
# 7. MENAMPILKAN HASIL PENGELOMPOKAN
# ==========================================

print("\n======================================")
print("      HASIL PENGELOMPOKAN DATASET")
print("======================================")

for kelas, jumlah in jumlah_berhasil.items():
    print(f"{kelas:<20}: {jumlah} gambar")

total = sum(jumlah_berhasil.values())

print("--------------------------------------")
print(f"Total berhasil  : {total}")
print(f"Tidak dikenali  : {len(tidak_dikenali)}")
print("--------------------------------------")

# ==========================================
# 8. MENAMPILKAN FILE YANG TIDAK DIKENALI
# ==========================================

if tidak_dikenali:

    print("\nFILE YANG BELUM DIKENALI:")

    for nama in tidak_dikenali:
        print(nama)

else:
    print("\nSemua file gambar berhasil dikenali.")

# ==========================================
# 9. SELESAI
# ==========================================

print("\nProses pengelompokan dataset selesai!")
