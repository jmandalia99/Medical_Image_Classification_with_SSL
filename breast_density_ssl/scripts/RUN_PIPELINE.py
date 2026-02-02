"""
MASTER PIPELINE - Run Complete SSL Experiment
Runs all steps in sequence with time tracking
"""

import subprocess
import time
import os

print("="*70)
print("MASTER PIPELINE FOR SSL MAMMOGRAPHY RESEARCH")
print("="*70)
print("\nThis will run:")
print("  1. CBIS-DDSM Preprocessing (~30-60 min)")
print("  2. SSL Pretraining on Combined Data (~3-4 hours)")
print("  3. 5-Fold Supervised Training (~3-5 hours)")
print("\nTotal estimated time: 8-12 hours")
print("="*70)

response = input("\nDo you want to continue? (yes/no): ")
if response.lower() not in ['yes', 'y']:
    print("Aborted.")
    exit(0)

start_time = time.time()
results = {}

# Step 1: CBIS Preprocessing
print("\n" + "="*70)
print("STEP 1/3: CBIS-DDSM PREPROCESSING")
print("="*70)

if os.path.exists("./data/CBIS_Processed") and os.path.exists("./data/CBIS_Split_5fold"):
    print("  ⚠ CBIS data already processed. Skipping...")
    skip_cbis = input("  Skip CBIS preprocessing? (yes/no): ")
    if skip_cbis.lower() not in ['yes', 'y']:
        step1_start = time.time()
        subprocess.run(["python", "1_preprocess_cbis.py"], check=True)
        results['cbis_preprocessing'] = time.time() - step1_start
else:
    step1_start = time.time()
    subprocess.run(["python", "1_preprocess_cbis.py"], check=True)
    results['cbis_preprocessing'] = time.time() - step1_start

# Step 2: SSL Pretraining
print("\n" + "="*70)
print("STEP 2/3: SSL PRETRAINING (COMBINED DATA)")
print("="*70)

if os.path.exists("./checkpoints/mae_resnet50_final.pth") and os.path.exists("./checkpoints/moco_resnet50_final.pth"):
    print("  ⚠ SSL checkpoints found. Skipping...")
    skip_ssl = input("  Skip SSL pretraining? (yes/no): ")
    if skip_ssl.lower() not in ['yes', 'y']:
        step2_start = time.time()
        subprocess.run(["python", "2_ssl_pretraining_combined.py"], check=True)
        results['ssl_pretraining'] = time.time() - step2_start
else:
    step2_start = time.time()
    subprocess.run(["python", "2_ssl_pretraining_combined.py"], check=True)
    results['ssl_pretraining'] = time.time() - step2_start

# Step 3: Supervised Training
print("\n" + "="*70)
print("STEP 3/3: 5-FOLD SUPERVISED TRAINING")
print("="*70)

step3_start = time.time()
subprocess.run(["python", "3_supervised_training_5fold.py"], check=True)
results['supervised_training'] = time.time() - step3_start

# Summary
total_time = time.time() - start_time

print("\n" + "="*70)
print("✓ PIPELINE COMPLETE!")
print("="*70)
print(f"\nTime breakdown:")
if 'cbis_preprocessing' in results:
    print(f"  CBIS Preprocessing: {results['cbis_preprocessing']/60:.1f} min")
if 'ssl_pretraining' in results:
    print(f"  SSL Pretraining: {results['ssl_pretraining']/3600:.2f} hours")
if 'supervised_training' in results:
    print(f"  Supervised Training: {results['supervised_training']/3600:.2f} hours")
print(f"\nTotal time: {total_time/3600:.2f} hours")

print(f"\nResults saved to:")
print(f"  ./results_5fold/")
print(f"\nCheckpoints saved to:")
print(f"  ./checkpoints/")
