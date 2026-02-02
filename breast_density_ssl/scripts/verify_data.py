"""
Data Verification Script
Checks if all required data is present before running experiments
"""

import os
from pathlib import Path

print("="*70)
print("DATA VERIFICATION")
print("="*70)

checks = {
    'passed': [],
    'failed': [],
    'warnings': []
}

# Check 1: INBreast images
print("\n[1/6] Checking INBreast images...")
inbreast_dir = "./data/JPG_INbreast_Adjusted"
if os.path.exists(inbreast_dir):
    inbreast_images = list(Path(inbreast_dir).glob("*.png"))
    print(f"  ✓ Found {len(inbreast_images)} INBreast images")
    checks['passed'].append(f"INBreast: {len(inbreast_images)} images")
    
    if len(inbreast_images) < 100:
        checks['warnings'].append("INBreast has very few images - verify extraction")
else:
    print(f"  ✗ INBreast directory not found: {inbreast_dir}")
    checks['failed'].append("INBreast images missing")

# Check 2: INBreast splits
print("\n[2/6] Checking INBreast 5-fold splits...")
split_dir = "./data/Split_5fold"
if os.path.exists(split_dir):
    folds_found = 0
    for fold in range(5):
        train_csv = os.path.join(split_dir, f"train_data_split{fold}.csv")
        test_csv = os.path.join(split_dir, f"test_data_split{fold}.csv")
        if os.path.exists(train_csv) and os.path.exists(test_csv):
            folds_found += 1
    
    print(f"  ✓ Found {folds_found}/5 folds")
    if folds_found == 5:
        checks['passed'].append("INBreast splits: 5/5 folds")
    else:
        checks['warnings'].append(f"INBreast splits: Only {folds_found}/5 folds found")
else:
    print(f"  ✗ Split directory not found: {split_dir}")
    checks['failed'].append("INBreast splits missing")

# Check 3: CBIS-DDSM raw data
print("\n[3/6] Checking CBIS-DDSM raw data...")
cbis_root = "./data/CBIS-DDSM"
if os.path.exists(cbis_root):
    # Count DICOM files
    dicom_count = 0
    for root, dirs, files in os.walk(cbis_root):
        dicom_count += sum(1 for f in files if f.lower().endswith('.dcm'))
    
    print(f"  ✓ Found {dicom_count} DICOM files")
    checks['passed'].append(f"CBIS-DDSM DICOM: {dicom_count} files")
    
    if dicom_count < 100:
        checks['warnings'].append("CBIS-DDSM has very few DICOMs - verify extraction")
else:
    print(f"  ✗ CBIS-DDSM directory not found: {cbis_root}")
    checks['failed'].append("CBIS-DDSM raw data missing")

# Check 4: CBIS-DDSM CSV metadata
print("\n[4/6] Checking CBIS-DDSM CSV files...")
csv_files = [
    "./data/calc_case_description_train_set.csv",
    "./data/calc_case_description_test_set.csv",
    "./data/mass_case_description_train_set.csv",
    "./data/mass_case_description_test_set.csv"
]

csv_found = 0
for csv_file in csv_files:
    if os.path.exists(csv_file):
        csv_found += 1

print(f"  Found {csv_found}/4 CSV files")
if csv_found == 4:
    checks['passed'].append("CBIS-DDSM CSV: 4/4 files")
else:
    checks['warnings'].append(f"CBIS-DDSM CSV: Only {csv_found}/4 files")

# Check 5: CBIS-DDSM processed (optional - created by script)
print("\n[5/6] Checking CBIS-DDSM processed images...")
cbis_processed = "./data/CBIS_Processed"
if os.path.exists(cbis_processed):
    processed_images = list(Path(cbis_processed).glob("*.png"))
    print(f"  ✓ Found {len(processed_images)} processed images")
    checks['passed'].append(f"CBIS-DDSM processed: {len(processed_images)} images")
else:
    print(f"  ℹ Not processed yet (will be created by step 1)")
    checks['warnings'].append("CBIS-DDSM not processed yet")

# Check 6: SSL checkpoints (optional - created by training)
print("\n[6/6] Checking SSL checkpoints...")
checkpoint_dir = "./checkpoints"
mae_ckpt = os.path.join(checkpoint_dir, "mae_resnet50_final.pth")
moco_ckpt = os.path.join(checkpoint_dir, "moco_resnet50_final.pth")

if os.path.exists(mae_ckpt) and os.path.exists(moco_ckpt):
    print(f"  ✓ Found both SSL checkpoints")
    checks['passed'].append("SSL checkpoints: MAE + MoCo")
else:
    print(f"  ℹ SSL checkpoints not found (will be created by step 2)")
    checks['warnings'].append("SSL checkpoints not trained yet")

# Summary
print("\n" + "="*70)
print("VERIFICATION SUMMARY")
print("="*70)

print(f"\n✓ Passed ({len(checks['passed'])}):")
for item in checks['passed']:
    print(f"  • {item}")

if checks['warnings']:
    print(f"\n⚠ Warnings ({len(checks['warnings'])}):")
    for item in checks['warnings']:
        print(f"  • {item}")

if checks['failed']:
    print(f"\n✗ Failed ({len(checks['failed'])}):")
    for item in checks['failed']:
        print(f"  • {item}")
    print("\n❌ CRITICAL: Cannot proceed without failed items!")
    print("Please ensure all required data is in place.")
else:
    print("\n✅ ALL REQUIRED DATA PRESENT!")
    print("\nYou can now run:")
    print("  python RUN_PIPELINE.py")
    print("\nOr run individual steps:")
    print("  1. python 1_preprocess_cbis.py")
    print("  2. python 2_ssl_pretraining_combined.py")
    print("  3. python 3_supervised_training_5fold.py")

print("\n" + "="*70)

# Disk space check
print("\nDisk Space Recommendations:")
print("  • CBIS_Processed: ~5-10 GB (PNGs)")
print("  • Checkpoints: ~500 MB (model weights)")
print("  • Results: ~50 MB (plots + JSON)")
print("  • Total: ~10 GB recommended")
