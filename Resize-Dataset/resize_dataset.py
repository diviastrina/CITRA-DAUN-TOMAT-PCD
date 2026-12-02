from pathlib import Path
import cv2

# Lokasi folder proyek
BASE_DIR = Path(__file__).resolve().parent

# Folder sumber dan hasil
FOLDER_INPUT = BASE_DIR / "Split-Dataset"
FOLDER_OUTPUT = BASE_DIR / "Resize-Dataset"

# Ukuran citra
UKURAN = (500, 500)

# Format gambar yang diproses
FORMAT_GAMBAR = {".jpg", ".jpeg", ".png", ".bmp"}

print("=" * 60)
print("PROSES RESIZE DATASET DAUN TOMAT")
print("=" * 60)

total_berhasil = 0
total_gagal = 0

for bagian in ["Training", "Testing"]:
    folder_bagian = FOLDER_INPUT / bagian

    if not folder_bagian.exists():
        print(f"Folder tidak ditemukan: {folder_bagian}")
        continue

    for folder_kelas in folder_bagian.iterdir():
        if not folder_kelas.is_dir():
            continue

        folder_output = FOLDER_OUTPUT / bagian / folder_kelas.name
        folder_output.mkdir(parents=True, exist_ok=True)

        berhasil = 0
        gagal = 0

        for file_gambar in folder_kelas.iterdir():
            if file_gambar.suffix.lower() not in FORMAT_GAMBAR:
                continue

            gambar = cv2.imread(str(file_gambar))

            if gambar is None:
                gagal += 1
                total_gagal += 1
                continue

            gambar_resize = cv2.resize(
                gambar,
                UKURAN,
                interpolation=cv2.INTER_AREA
            )

            lokasi_output = folder_output / file_gambar.name

            if cv2.imwrite(str(lokasi_output), gambar_resize):
                berhasil += 1
                total_berhasil += 1
            else:
                gagal += 1
                total_gagal += 1

        print(
            f"{bagian} - {folder_kelas.name}: "
            f"{berhasil} berhasil, {gagal} gagal"
        )

print("=" * 60)
print(f"TOTAL BERHASIL : {total_berhasil}")
print(f"TOTAL GAGAL    : {total_gagal}")
print("UKURAN OUTPUT  : 500 x 500 piksel")
print("=" * 60)
