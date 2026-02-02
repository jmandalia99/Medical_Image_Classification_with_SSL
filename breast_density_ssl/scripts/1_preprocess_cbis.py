"""
CBIS-DDSM Preprocessing - Match by Patient ID
Works with actual CBIS-DDSM download structure (not CSV paths)
"""

import pandas as pd
import pydicom
import numpy as np
from PIL import Image
import os
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm
import re

# ==================== CONFIGURATION ====================
CBIS_ROOT = "./data/CBIS-DDSM"
OUTPUT_DIR = "./data/CBIS_Processed"
SPLITS_DIR = "./data/CBIS_Split_5fold"

CSV_FILES = [
    "./data/mass_case_description_train_set.csv", 
    "./data/mass_case_description_test_set.csv"
]

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SPLITS_DIR, exist_ok=True)

print("="*70)
print("CBIS-DDSM PREPROCESSING - MASS CASES")
print("="*70)

# ==================== LOAD METADATA ====================
print("\n[Step 1/4] Loading Mass CSV metadata...")

all_dfs = []
for csv_file in CSV_FILES:
    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file)
        all_dfs.append(df)
        print(f"  ✓ {os.path.basename(csv_file)}: {len(df)} cases")

if not all_dfs:
    print("\nERROR: No CSV files found!")
    exit(1)

metadata = pd.concat(all_dfs, ignore_index=True)
print(f"\n  Total Mass cases: {len(metadata)}")

print(f"\nBreast density distribution:")
for density, count in metadata['breast_density'].value_counts().sort_index().items():
    print(f"  Density {density}: {count} cases")

# Build patient_id -> density mapping
patient_to_density = {}
for _, row in metadata.iterrows():
    patient_id = str(row['patient_id'])
    density = row['breast_density']
    
    if pd.notna(density) and density in [1, 2, 3, 4]:
        patient_to_density[patient_id] = int(density)

print(f"\n  ✓ {len(patient_to_density)} patients with density labels")

# ==================== FIND ALL MASS DICOMS ====================
print("\n[Step 2/4] Scanning for Mass DICOM files...")

all_dicoms = []
for root, dirs, files in os.walk(CBIS_ROOT):
    # Only Mass folders
    if 'Mass-' in root:
        for file in files:
            if file.lower().endswith('.dcm'):
                all_dicoms.append(os.path.join(root, file))

print(f"  ✓ Found {len(all_dicoms)} Mass DICOM files")

if len(all_dicoms) == 0:
    print("\nERROR: No DICOM files found!")
    exit(1)

# ==================== MATCH FILES TO PATIENTS ====================
print("\n[Step 3/4] Matching DICOM files to patient IDs...")

def extract_patient_id_from_path(path):
    """
    Extract patient ID from folder name
    Handles: Mass-Training_P_01604_LEFT_CC_1 → P_01604
    """
    parts = Path(path).parts
    
    for part in parts:
        # Look for Mass-Training_P_XXXXX or Mass-Test_P_XXXXX
        if 'Mass-' in part and 'P_' in part:
            # Extract P_XXXXX using regex
            match = re.search(r'P_\d{5}', part)
            if match:
                return match.group(0)
    
    return None

def convert_dicom_to_png(dicom_path, output_path):
    """Convert DICOM to normalized PNG"""
    try:
        dcm = pydicom.dcmread(dicom_path)
        img_array = dcm.pixel_array.astype(np.float32)
        
        img_min, img_max = img_array.min(), img_array.max()
        if img_max > img_min:
            img_array = (img_array - img_min) / (img_max - img_min)
            img_array = (img_array * 255).astype(np.uint8)
        else:
            img_array = np.zeros_like(img_array, dtype=np.uint8)
        
        Image.fromarray(img_array).save(output_path)
        return True
    except Exception as e:
        return False

processed_data = []
no_patient_id = 0
no_density = 0
conversion_failed = 0

for dicom_path in tqdm(all_dicoms, desc="  Processing"):
    # Extract patient ID from path
    patient_id = extract_patient_id_from_path(dicom_path)
    
    if not patient_id:
        no_patient_id += 1
        continue
    
    # Get density for this patient
    density = patient_to_density.get(patient_id)
    
    if not density:
        no_density += 1
        continue
    
    # Create output filename
    png_filename = f"mass_{patient_id}_{Path(dicom_path).stem}.png"
    output_path = os.path.join(OUTPUT_DIR, png_filename)
    
    # Convert
    if convert_dicom_to_png(dicom_path, output_path):
        processed_data.append({
            'filename': png_filename,
            'patient_id': patient_id,
            'density': density,
            'original_path': dicom_path
        })
    else:
        conversion_failed += 1

print(f"\n  Processing summary:")
print(f"    ✓ Successfully processed: {len(processed_data)}")
print(f"    ✗ No patient ID found: {no_patient_id}")
print(f"    ✗ No density label: {no_density}")
print(f"    ✗ Conversion failed: {conversion_failed}")

if len(processed_data) == 0:
    print("\n" + "="*70)
    print("ERROR: No images processed!")
    print("="*70)
    
    # Debug
    print("\nSample paths and extracted IDs:")
    for path in all_dicoms[:5]:
        pid = extract_patient_id_from_path(path)
        density = patient_to_density.get(pid) if pid else None
        print(f"  Path: {path}")
        print(f"    → Patient ID: {pid}")
        print(f"    → Density: {density}")
    
    exit(1)

# ==================== CREATE SPLITS ====================
print("\n[Step 4/4] Creating master CSV and splits...")

df = pd.DataFrame(processed_data)
df = df[df['density'].isin([1, 2, 3, 4])]

print(f"\n  Final dataset: {len(df)} images")
print(f"\n  Density distribution:")
for density, count in df['density'].value_counts().sort_index().items():
    print(f"    Density {density}: {count} ({count/len(df)*100:.1f}%)")

# Save master CSV
master_csv = os.path.join(OUTPUT_DIR, "cbis_mass_images.csv")
df[['filename', 'density']].to_csv(master_csv, index=False)
print(f"\n  ✓ Saved: {master_csv}")

# Check if we have enough samples for 5-fold
min_samples = df['density'].value_counts().min()
if min_samples < 5:
    print(f"\n  ⚠ Warning: Density class {df['density'].value_counts().idxmin()} has only {min_samples} samples")
    print(f"    Using 3-fold instead of 5-fold")
    n_splits = 3
else:
    n_splits = 5

# Create splits
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
print(f"\n  Creating {n_splits}-fold splits:")

for fold_idx, (train_idx, test_idx) in enumerate(skf.split(df, df['density'])):
    train_df = df.iloc[train_idx][['filename', 'density']].copy()
    test_df = df.iloc[test_idx][['filename', 'density']].copy()
    
    train_df.columns = ['path', 'label']
    test_df.columns = ['path', 'label']
    
    train_df.to_csv(os.path.join(SPLITS_DIR, f'train_data_split{fold_idx}.csv'), index=False)
    test_df.to_csv(os.path.join(SPLITS_DIR, f'test_data_split{fold_idx}.csv'), index=False)
    
    print(f"    Fold {fold_idx}: Train={len(train_df)}, Test={len(test_df)}")

print("\n" + "="*70)
print("✓ PREPROCESSING COMPLETE!")
print("="*70)
print(f"Images: {OUTPUT_DIR}")
print(f"Splits: {SPLITS_DIR}")
print(f"Total images: {len(df)} Mass cases")
print(f"\nCombined with INBreast (~400), you'll have ~{len(df) + 400} images for SSL")
print(f"\nNext step:")
print(f"  python 2_ssl_pretraining_combined.py")