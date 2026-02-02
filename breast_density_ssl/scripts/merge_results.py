#!/usr/bin/env python3
"""
merge_results.py - Merge results from all GPUs and create final visualizations
Run after all parallel experiments complete
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix
from scipy import stats

RESULTS_DIR = "./results_5fold_parallel"
OUTPUT_DIR = "./results_5fold_final"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*70)
print("MERGING RESULTS FROM ALL GPUs")
print("="*70)

# Load all result files
all_results = []
for i in range(8):
    filepath = os.path.join(RESULTS_DIR, f'results_gpu{i}.json')
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            results = json.load(f)
            all_results.extend(results)
            print(f"✓ GPU {i}: {len(results)} experiments")

print(f"\nTotal experiments loaded: {len(all_results)}")
print(f"Expected: 60 (4 methods × 3 fractions × 5 folds)")

if len(all_results) != 60:
    print(f"⚠ WARNING: Missing {60 - len(all_results)} experiments!")

# Save merged results
merged_file = os.path.join(OUTPUT_DIR, 'all_results_merged.json')
with open(merged_file, 'w') as f:
    json.dump(all_results, f, indent=2)
print(f"\n✓ Saved merged results: {merged_file}")

# Create summary statistics
print("\n" + "="*70)
print("SUMMARY STATISTICS")
print("="*70)

summary_data = []
for r in all_results:
    summary_data.append({
        'Method': r['pretraining'].upper(),
        'Label %': int(r['label_fraction'] * 100),
        'Fold': r['fold'],
        'Test Acc': r['test_accuracy'],
        'F1-Macro': r['test_f1_macro'],
        'ROC-AUC': r['test_roc_auc_macro']
    })

df = pd.DataFrame(summary_data)

# Group by method and label fraction
summary = df.groupby(['Method', 'Label %']).agg({
    'Test Acc': ['mean', 'std'],
    'F1-Macro': ['mean', 'std'],
    'ROC-AUC': ['mean', 'std']
}).round(4)

print("\n" + summary.to_string())

# Save summary
summary.to_csv(os.path.join(OUTPUT_DIR, 'summary_statistics.csv'))

# Quick visualization
print("\n" + "="*70)
print("CREATING VISUALIZATIONS")
print("="*70)

colors = {'SCRATCH': '#e74c3c', 'IMAGENET': '#3498db', 'MAE': '#2ecc71', 'MOCO': '#9b59b6'}

# Test Accuracy plot
plt.figure(figsize=(12, 7))
for method in ['SCRATCH', 'IMAGENET', 'MAE', 'MOCO']:
    method_data = df[df['Method'] == method].groupby('Label %')['Test Acc'].agg(['mean', 'std'])
    plt.errorbar(method_data.index, method_data['mean'], yerr=method_data['std'],
                marker='o', label=method, color=colors[method],
                linewidth=2.5, markersize=10, capsize=5)

plt.xlabel('% Training Labels Used', fontsize=14, fontweight='bold')
plt.ylabel('Test Accuracy (Mean ± Std)', fontsize=14, fontweight='bold')
plt.title('Test Accuracy - 5-Fold CV on INBreast', fontsize=16, fontweight='bold')
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.ylim([0.4, 0.85])
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'test_accuracy.png'), dpi=300)
print("✓ Saved: test_accuracy.png")

# F1-Score plot
plt.figure(figsize=(12, 7))
for method in ['SCRATCH', 'IMAGENET', 'MAE', 'MOCO']:
    method_data = df[df['Method'] == method].groupby('Label %')['F1-Macro'].agg(['mean', 'std'])
    plt.errorbar(method_data.index, method_data['mean'], yerr=method_data['std'],
                marker='s', label=method, color=colors[method],
                linewidth=2.5, markersize=10, capsize=5)

plt.xlabel('% Training Labels Used', fontsize=14, fontweight='bold')
plt.ylabel('F1-Score Macro (Mean ± Std)', fontsize=14, fontweight='bold')
plt.title('F1-Score - 5-Fold CV on INBreast', fontsize=16, fontweight='bold')
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.ylim([0.3, 0.8])
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'f1_score.png'), dpi=300)
print("✓ Saved: f1_score.png")

# ROC-AUC plot
plt.figure(figsize=(12, 7))
for method in ['SCRATCH', 'IMAGENET', 'MAE', 'MOCO']:
    method_data = df[df['Method'] == method].groupby('Label %')['ROC-AUC'].agg(['mean', 'std'])
    plt.errorbar(method_data.index, method_data['mean'], yerr=method_data['std'],
                marker='D', label=method, color=colors[method],
                linewidth=2.5, markersize=10, capsize=5)

plt.xlabel('% Training Labels Used', fontsize=14, fontweight='bold')
plt.ylabel('ROC-AUC Macro (Mean ± Std)', fontsize=14, fontweight='bold')
plt.title('ROC-AUC - 5-Fold CV on INBreast', fontsize=16, fontweight='bold')
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.ylim([0.5, 0.95])
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'roc_auc.png'), dpi=300)
print("✓ Saved: roc_auc.png")

plt.close('all')

print("\n" + "="*70)
print("✓ MERGE COMPLETE!")
print("="*70)
print(f"Results directory: {OUTPUT_DIR}/")
print(f"  - all_results_merged.json")
print(f"  - summary_statistics.csv")
print(f"  - test_accuracy.png")
print(f"  - f1_score.png")
print(f"  - roc_auc.png")
