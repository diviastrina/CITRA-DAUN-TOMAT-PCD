
from pathlib import Path
import cv2

BASE_DIR = Path(__file__).resolve().parent

FOLDER_INPUT = BASE_DIR / "Resize-Dataset"
FOLDER_OUTPUT = BASE_DIR / "Grayscale-Dataset"

FORMAT_GAMBAR = {".jpg", ".jpeg", ".png", ".bmp"}

print("=" * 60)
print("PROSES KONVERSI RGB KE GRAYSCALE")
print("=" * 60)

total_berhasil = 0
total_gagal = 0

for bagian in ["Training", "Testing"]:
    folder_bagian = FOLDER_INPUT / bagian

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

            grayscale = cv2.cvtColor(
                gambar,
                cv2.COLOR_BGR2GRAY
            )

            lokasi_output = folder_output / file_gambar.name

            if cv2.imwrite(str(lokasi_output), grayscale):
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
print("=" * 60)
