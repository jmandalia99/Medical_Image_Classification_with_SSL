# Quick diagnostic script
import pandas as pd
from pathlib import Path

# Load one CSV
df = pd.read_csv('./data/mass_case_description_train_set.csv')

# Check columns
print("CSV Columns:")
print(df.columns.tolist())

# Show sample patient IDs
print("\nSample patient_id values:")
print(df['patient_id'].head(10).tolist())

# Check if image file path exists
if 'image file path' in df.columns:
    print("\nSample image file paths:")
    print(df['image file path'].head(3).tolist())

# Show actual folder structure
import os
print("\nActual CBIS-DDSM folder structure (first few):")
for root, dirs, files in os.walk('./data/CBIS-DDSM'):
    if 'Mass-' in root and len(files) > 0:
        print(f"  {root}")
        if len([x for x in os.walk('./data/CBIS-DDSM') if 'Mass-' in x[0]]) > 3:
            break
        