import os
import time
import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter, maximum_filter
from sklearn.model_selection import train_test_split

# ==============================================================================
# 1. KONFIGURASI DIREKTORI & PARAMETER EKSPERIMEN
# ==============================================================================
BASE_DIR = "dataset_mc_unet"
IMAGE_DIR = os.path.join(BASE_DIR, "images")
JSON_DIR = os.path.join(BASE_DIR, "labels_json")
MASK_2D_DIR = os.path.join(BASE_DIR, "masks_2d")

# Direktori output utama untuk eksperimen
EXP_DIR = os.path.join(BASE_DIR, "experiment_output")
GT_BINARY_DIR = os.path.join(EXP_DIR, "00_ground_truth_binary")

KERNEL_SIZE = 3                     # Kernel 3x3 sesuai jurnal Masa et al. (2024)
SPLIT_RATIO = (0.7, 0.2, 0.1)       # Rasio Train : Val : Test (70% : 20% : 10%)
RANDOM_SEED = 42
VALID_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

# Target objek pada Ground Truth Biner untuk evaluasi thresholding nanti:
# "whole_leaf"   -> Menggabungkan leaf (1), disease (2), spot (3) menjadi objek (255) vs background (0)
# "disease_only" -> Hanya mengambil disease (2) & spot (3) menjadi objek (255)
GT_TARGET_MODE = "whole_leaf"       # Wajib "whole_leaf" karena poligon target di masks_2d bernilai ID 1
GRAY_ENHANCE_MODE = "lab_a_disease" # Tetap pertahankan peningkatan kontras bercak penyakit L*a*b*

# ==============================================================================
# 2. TAHAP 1: VALIDASI KELENGKAPAN DATA & PEMBAGIAN DATASET DI AWAL (SPLIT)
# ==============================================================================
def validate_and_split_dataset():
    print("=" * 70)
    print("TAHAP 1: VALIDASI KELENGKAPAN DATA & PEMBAGIAN DATASET (7 : 2 : 1)")
    print("=" * 70)

    records = []
    missing_items = []

    image_files = sorted([
        f for f in os.listdir(IMAGE_DIR)
        if f.lower().endswith(VALID_EXT)
    ])

    for fname in image_files:
        base_name = os.path.splitext(fname)[0]
        img_path = os.path.join(IMAGE_DIR, fname)
        json_path = os.path.join(JSON_DIR, base_name + ".json")
        mask_path = os.path.join(MASK_2D_DIR, base_name + ".png")

        # Cek keberadaan file JSON dan Mask 2D
        if not os.path.exists(json_path) or not os.path.exists(mask_path):
            missing_items.append((fname, os.path.exists(json_path), os.path.exists(mask_path)))
            continue

        img = cv2.imread(img_path)
        mask_2d = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if img is None or mask_2d is None:
            missing_items.append((fname, "File rusak/tidak terbaca"))
            continue

        if img.shape[:2] != mask_2d.shape[:2]:
            print(f"[WARNING] Dimensi tidak cocok pada {fname}: img={img.shape[:2]} vs mask={mask_2d.shape[:2]}")
            continue

        # Ambil kelas tertinggi pada mask untuk Stratified Split agar distribusi penyakit seimbang
        unique_ids = np.unique(mask_2d)
        dominant_class = int(unique_ids.max())

        records.append({
            "base_name": base_name,
            "orig_filename": fname,
            "image_path": img_path,
            "json_path": json_path,
            "mask_2d_path": mask_path,
            "height": img.shape[0],
            "width": img.shape[1],
            "present_classes": str(list(unique_ids)),
            "stratify_label": dominant_class
        })

    df_valid = pd.DataFrame(records)
    if df_valid.empty:
        raise RuntimeError("Tidak ada pasangan data valid yang ditemukan! Pastikan kode mask sudah dijalankan.")

    # --- PROSES SPLITTING DILAKUKAN DI AWAL SEBELUM FILTERING ---
    train_r, val_r, test_r = SPLIT_RATIO
    class_counts = df_valid["stratify_label"].value_counts()
    stratify_col = df_valid["stratify_label"] if (class_counts.min() >= 3) else None

    df_train, df_temp = train_test_split(
        df_valid,
        test_size=(1.0 - train_r),
        stratify=stratify_col,
        random_state=RANDOM_SEED
    )

    val_rel = val_r / (val_r + test_r)
    stratify_temp = (
        df_temp["stratify_label"]
        if (stratify_col is not None and df_temp["stratify_label"].value_counts().min() >= 2)
        else None
    )

    df_val, df_test = train_test_split(
        df_temp,
        test_size=(1.0 - val_rel),
        stratify=stratify_temp,
        random_state=RANDOM_SEED
    )

    df_train = df_train.copy(); df_train["split"] = "train"
    df_val = df_val.copy();     df_val["split"] = "val"
    df_test = df_test.copy();   df_test["split"] = "test"

    df_split = pd.concat([df_train, df_val, df_test], ignore_index=True)

    # Buat ID standar per split dan simpan Ground Truth Binary Mask sesuai foldernya
    for sp in ["train", "val", "test"]:
        os.makedirs(os.path.join(GT_BINARY_DIR, sp), exist_ok=True)

    std_ids = []
    gt_bin_paths = []
    split_counters = {"train": 0, "val": 0, "test": 0}

    for _, row in df_split.iterrows():
        sp = row["split"]
        split_counters[sp] += 1
        std_id = f"{sp}_{split_counters[sp]:04d}_{row['base_name']}"
        std_ids.append(std_id)

        mask_2d = cv2.imread(row["mask_2d_path"], cv2.IMREAD_GRAYSCALE)
        if GT_TARGET_MODE == "whole_leaf":
            gt_binary = np.where(mask_2d > 0, 255, 0).astype(np.uint8)
        else:
            gt_binary = np.where(mask_2d >= 2, 255, 0).astype(np.uint8)

        gt_out_path = os.path.join(GT_BINARY_DIR, sp, f"{std_id}_gt.png")
        cv2.imwrite(gt_out_path, gt_binary)
        gt_bin_paths.append(gt_out_path)

    df_split.insert(0, "standard_id", std_ids)
    df_split["gt_binary_path"] = gt_bin_paths

    print(f"Total Citra Ditemukan    : {len(image_files)}")
    print(f"Total Pasangan Valid     : {len(df_split)}")
    print(f"Data Tidak Lengkap       : {len(missing_items)}")
    print("\nRincian Pembagian Dataset:")
    print(df_split["split"].value_counts().to_string())
    print("=" * 70 + "\n")

    return df_split

# ==============================================================================
# 3. FUNGSI KONVERSI GRAYSCALE & METODE FILTERING (KERNEL 3x3)
# ==============================================================================
def to_grayscale_luminance(img_bgr, mode="lab_a_disease"):
    """Meningkatkan kontras bercak penyakit/daun terhadap background abu-abu sebelum filtering"""
    if mode == "lab_a_disease":
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        _, a_channel, b_channel = cv2.split(lab)
        return cv2.addWeighted(a_channel, 0.7, b_channel, 0.3, 0)
    elif mode == "hsv_saturation":
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        _, s_channel, _ = cv2.split(hsv)
        return s_channel
    else:
        b, g, r = cv2.split(img_bgr)
        gray = (0.299 * r) + (0.587 * g) + (0.114 * b)
        return np.clip(gray, 0, 255).astype(np.uint8)

def apply_no_filter(gray_img):
    return gray_img.copy()

def apply_gaussian_filter(gray_img, ksize=3):
    return cv2.GaussianBlur(gray_img, (ksize, ksize), 0)

def apply_median_filter(gray_img, ksize=3):
    return cv2.medianBlur(gray_img, ksize)

def apply_conservative_filter(gray_img, ksize=3):
    """Conservative Filter: membatasi piksel pusat di antara min & max 8 piksel tetangga"""
    footprint = np.ones((ksize, ksize), dtype=bool)
    center = ksize // 2
    footprint[center, center] = False

    neighbor_min = minimum_filter(gray_img, footprint=footprint, mode="reflect")
    neighbor_max = maximum_filter(gray_img, footprint=footprint, mode="reflect")

    filtered = np.where(gray_img > neighbor_max, neighbor_max, gray_img)
    filtered = np.where(filtered < neighbor_min, neighbor_min, filtered)
    return filtered.astype(np.uint8)

# ==============================================================================
# 4. TAHAP 2: EKSEKUSI SKENARIO FILTERING, PENYIMPANAN & LOGGING WAKTU
# ==============================================================================
def run_filtering_experiments(df_split, ksize=3):
    print("=" * 70)
    print(f"TAHAP 2: EKSEKUSI SKENARIO FILTERING (KERNEL {ksize}x{ksize}) & LOGGING WAKTU")
    print("=" * 70)

    scenarios = {
        "01_no_filter_baseline": ("nofilter", apply_no_filter),
        f"02_gaussian_{ksize}x{ksize}": ("gaussian", lambda img: apply_gaussian_filter(img, ksize)),
        f"03_median_{ksize}x{ksize}": ("median", lambda img: apply_median_filter(img, ksize)),
        f"04_conservative_{ksize}x{ksize}": ("conservative", lambda img: apply_conservative_filter(img, ksize)),
    }

    # Buat struktur folder: <skenario>/<split>/
    for sc_folder in scenarios.keys():
        for sp in ["train", "val", "test"]:
            os.makedirs(os.path.join(EXP_DIR, sc_folder, sp), exist_ok=True)

    # Pre-load dan konversi ke grayscale agar waktu yang dicatat murni waktu proses filtering
    gray_cache = []
    for _, row in df_split.iterrows():
        img_bgr = cv2.imread(row["image_path"])
        gray_img = to_grayscale_luminance(img_bgr, mode=GRAY_ENHANCE_MODE)
        gray_cache.append((row["standard_id"], row["split"], row["base_name"], gray_img))

    timing_logs = []
    scenario_paths = {sc: [] for sc in scenarios.keys()}

    for sc_folder, (tag, filter_fn) in scenarios.items():
        total_time_sec = 0.0

        for std_id, sp, base_name, gray_img in gray_cache:
            # --- Mulai catat waktu komputasi filtering ---
            t_start = time.perf_counter()
            result_img = filter_fn(gray_img)
            t_end = time.perf_counter()
            # --- Selesai catat waktu ---

            elapsed_ms = (t_end - t_start) * 1000.0
            total_time_sec += (t_end - t_start)

            out_fname = f"{std_id}_{tag}.png"
            out_fpath = os.path.join(EXP_DIR, sc_folder, sp, out_fname)
            cv2.imwrite(out_fpath, result_img)

            scenario_paths[sc_folder].append(out_fpath)
            timing_logs.append({
                "standard_id": std_id,
                "split": sp,
                "original_name": base_name,
                "scenario": sc_folder,
                "kernel_size": f"{ksize}x{ksize}" if tag != "nofilter" else "None",
                "computation_time_ms": round(elapsed_ms, 4),
                "output_path": out_fpath
            })

        avg_ms = (total_time_sec / len(gray_cache)) * 1000.0
        print(f"  {sc_folder:<24} | Total: {total_time_sec:.4f} dtk | Rata-rata: {avg_ms:.4f} ms/citra")

    # Tambahkan kolom path hasil filtering ke manifest utama
    df_manifest = df_split.copy()
    for sc_folder, paths in scenario_paths.items():
        df_manifest[f"path_{sc_folder}"] = paths

    # Simpan file CSV Manifest & Laporan Waktu
    manifest_csv = os.path.join(EXP_DIR, "dataset_manifest.csv")
    timing_csv = os.path.join(EXP_DIR, "laporan_waktu_filtering.csv")
    summary_csv = os.path.join(EXP_DIR, "ringkasan_waktu_filtering.csv")

    df_manifest.to_csv(manifest_csv, index=False)

    df_timing = pd.DataFrame(timing_logs)
    df_timing.to_csv(timing_csv, index=False)

    df_summary = df_timing.groupby(["scenario", "split"])["computation_time_ms"].agg(
        jumlah_citra="count",
        total_waktu_ms="sum",
        rata_rata_ms="mean",
        std_dev_ms="std",
        min_ms="min",
        max_ms="max"
    ).reset_index()
    df_summary.to_csv(summary_csv, index=False)

    print("-" * 70)
    print(f"Manifest dataset tersimpan di   : {manifest_csv}")
    print(f"Log waktu detail tersimpan di   : {timing_csv}")
    print(f"Ringkasan waktu tersimpan di    : {summary_csv}")
    print("=" * 70)

    return df_manifest

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    df_split_data = validate_and_split_dataset()
    df_final_manifest = run_filtering_experiments(df_split_data, ksize=KERNEL_SIZE)