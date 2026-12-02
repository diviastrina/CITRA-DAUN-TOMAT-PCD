
from pathlib import Path
import random
import shutil

# ==========================================
# 1. PENGATURAN FOLDER
# ==========================================

# Lokasi folder utama proyek
folder_proyek = Path(__file__).resolve().parent.parent

# Folder sumber dataset yang sudah dikelompokkan
folder_input = folder_proyek / "Dataset_Kelompok"

# Folder output langsung di dalam Split-Dataset
folder_output = Path(__file__).resolve().parent

# Pengaturan pembagian dataset
rasio_testing = 0.20
random_seed = 42

# Ekstensi file gambar
ekstensi_gambar = {".jpg", ".jpeg", ".png", ".bmp"}

# Nama kelas
daftar_kelas = [
    "Bacterial_Spot",
    "Late_Blight",
    "Early_Blight",
    "Leaf_Mold"
]

# ==========================================
# 2. CEK FOLDER SUMBER
# ==========================================

if not folder_input.exists():
    raise FileNotFoundError(
        f"Folder sumber tidak ditemukan: {folder_input}"
    )

random.seed(random_seed)

# ==========================================
# 3. PROSES PEMBAGIAN DATASET
# ==========================================

for kelas in daftar_kelas:

    folder_kelas = folder_input / kelas

    if not folder_kelas.exists():
        print(f"[PERINGATAN] Folder kelas tidak ditemukan: {kelas}")
        continue

    # Mengambil seluruh file gambar
    daftar_file = [
        file for file in folder_kelas.iterdir()
        if file.is_file() and file.suffix.lower() in ekstensi_gambar
    ]

    # Mengelompokkan gambar berdasarkan UUID
    kelompok_uuid = {}

    for file in daftar_file:

        # UUID merupakan bagian nama file sebelum tanda ___
        uuid = file.name.split("___")[0]

        if uuid not in kelompok_uuid:
            kelompok_uuid[uuid] = []

        kelompok_uuid[uuid].append(file)

    # Mengacak kelompok UUID
    daftar_uuid = list(kelompok_uuid.keys())
    random.shuffle(daftar_uuid)

    # Menghitung jumlah kelompok untuk data testing
    jumlah_testing = round(len(daftar_uuid) * rasio_testing)

    uuid_testing = set(daftar_uuid[:jumlah_testing])

    # Membuat folder output langsung di Split-Dataset
    folder_training = folder_output / "Training" / kelas
    folder_testing = folder_output / "Testing" / kelas

    folder_training.mkdir(parents=True, exist_ok=True)
    folder_testing.mkdir(parents=True, exist_ok=True)

    jumlah_training = 0
    jumlah_data_testing = 0

    # Menyalin gambar ke folder masing-masing
    for uuid, daftar_gambar in kelompok_uuid.items():

        if uuid in uuid_testing:
            folder_tujuan = folder_testing
            jumlah_data_testing += len(daftar_gambar)
        else:
            folder_tujuan = folder_training
            jumlah_training += len(daftar_gambar)

        for file in daftar_gambar:
            shutil.copy2(file, folder_tujuan / file.name)

    # Menampilkan hasil pembagian
    print(f"\nKelas: {kelas}")
    print(f"Total gambar : {len(daftar_file)}")
    print(f"Training     : {jumlah_training}")
    print(f"Testing      : {jumlah_data_testing}")

# ==========================================
# 4. SELESAI
# ==========================================

print("\n===================================")
print("PEMBAGIAN DATASET SELESAI!")
print(f"Lokasi output: {folder_output}")
print("===================================")
