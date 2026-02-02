"""
Phase 2: Supervised Training - INBreast 5-Fold Cross-Validation
60 experiments: 4 methods × 3 label fractions × 5 folds
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import pandas as pd
from PIL import Image
import os
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import json
from tqdm import tqdm
import time

# ==================== CONFIG ====================
class Config:
    INBREAST_IMG_DIR = "./data/JPG_INbreast_Adjusted"
    INBREAST_SPLIT_DIR = "./data/Split_5fold"
    SSL_CHECKPOINT_DIR = "./checkpoints"
    RESULTS_DIR = "./results_5fold"
    
    BATCH_SIZE = 16
    EPOCHS = 30
    LEARNING_RATE = 1e-4
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NUM_WORKERS = 8
    
    LABEL_FRACTIONS = [0.25, 0.50, 1.0]
    PRETRAINING_METHODS = ['scratch', 'imagenet', 'mae', 'moco']
    NUM_FOLDS = 5  # NOW USING ALL 5 FOLDS!
    NUM_CLASSES = 4

os.makedirs(Config.RESULTS_DIR, exist_ok=True)

print("="*70)
print("SUPERVISED TRAINING - INBREAST 5-FOLD CROSS-VALIDATION")
print("="*70)
print(f"60 experiments: 4 methods × 3 label fractions × 5 folds")
print(f"Device: {Config.DEVICE}")

# ==================== DATASET ====================
class MammogramDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None, label_fraction=1.0):
        df = pd.read_csv(csv_file)
        
        if label_fraction < 1.0:
            df, _ = train_test_split(df, train_size=label_fraction, 
                                    stratify=df['label'], random_state=42)
        
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row['path'])
        img = Image.open(img_path).convert('RGB')
        label = int(row['label']) - 1
        
        if self.transform:
            img = self.transform(img)
        
        return img, label

# ==================== MODEL ====================
def create_model(pretraining='scratch'):
    if pretraining == 'scratch':
        model = models.resnet50(pretrained=False)
    elif pretraining == 'imagenet':
        model = models.resnet50(pretrained=True)
    elif pretraining == 'mae':
        model = models.resnet50(pretrained=False)
        checkpoint_path = os.path.join(Config.SSL_CHECKPOINT_DIR, 'mae_resnet50_final.pth')
        if os.path.exists(checkpoint_path):
            state_dict = torch.load(checkpoint_path, map_location='cpu')
            model_dict = model.state_dict()
            pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and 'fc' not in k}
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)
    elif pretraining == 'moco':
        model = models.resnet50(pretrained=False)
        checkpoint_path = os.path.join(Config.SSL_CHECKPOINT_DIR, 'moco_resnet50_final.pth')
        if os.path.exists(checkpoint_path):
            state_dict = torch.load(checkpoint_path, map_location='cpu')
            model_dict = model.state_dict()
            pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and 'fc' not in k}
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)
    
    model.fc = nn.Linear(model.fc.in_features, Config.NUM_CLASSES)
    return model

# ==================== TRAINING ====================
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    return running_loss / len(loader), accuracy_score(all_labels, all_preds)

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return running_loss / len(loader), accuracy_score(all_labels, all_preds), all_preds, all_labels

def train_and_evaluate(model, train_loader, test_loader, device, epochs=30):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_acc = 0.0
    best_preds, best_labels = None, None
    
    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc, test_preds, test_labels = validate(model, test_loader, criterion, device)
        scheduler.step()
        
        if test_acc > best_acc:
            best_acc = test_acc
            best_preds = test_preds
            best_labels = test_labels
    
    return best_acc, best_preds, best_labels

# ==================== EXPERIMENT ====================
def run_experiment(pretraining, label_fraction, fold):
    print(f"\n  Fold {fold}: {pretraining.upper()} | {int(label_fraction*100)}%", end=" ... ")
    
    train_csv = os.path.join(Config.INBREAST_SPLIT_DIR, f'train_data_split{fold}.csv')
    test_csv = os.path.join(Config.INBREAST_SPLIT_DIR, f'test_data_split{fold}.csv')
    
    if not os.path.exists(train_csv):
        print(f"SKIP (file not found)")
        return None
    
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = MammogramDataset(train_csv, Config.INBREAST_IMG_DIR, train_transform, label_fraction)
    test_dataset = MammogramDataset(test_csv, Config.INBREAST_IMG_DIR, test_transform, 1.0)
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, 
                             num_workers=Config.NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False,
                            num_workers=Config.NUM_WORKERS, pin_memory=True)
    
    model = create_model(pretraining).to(Config.DEVICE)
    
    best_acc, preds, labels = train_and_evaluate(model, train_loader, test_loader, Config.DEVICE, Config.EPOCHS)
    
    print(f"Acc: {best_acc:.4f}")
    
    result = {
        'pretraining': pretraining,
        'label_fraction': label_fraction,
        'fold': fold,
        'accuracy': float(best_acc),
        'predictions': [int(x) for x in preds],
        'labels': [int(x) for x in labels]
    }
    
    return result

# ==================== MAIN ====================
def run_all_experiments():
    all_results = []
    total = len(Config.PRETRAINING_METHODS) * len(Config.LABEL_FRACTIONS) * Config.NUM_FOLDS
    current = 0
    
    for pretraining in Config.PRETRAINING_METHODS:
        for label_frac in Config.LABEL_FRACTIONS:
            print(f"\n{'='*70}")
            print(f"{pretraining.upper()} | {int(label_frac*100)}% labels")
            print(f"{'='*70}")
            
            fold_results = []
            
            for fold in range(Config.NUM_FOLDS):
                current += 1
                print(f"Progress: {current}/{total}", end=" | ")
                
                result = run_experiment(pretraining, label_frac, fold)
                
                if result:
                    fold_results.append(result)
                    all_results.append(result)
            
            # Calculate statistics across folds
            if fold_results:
                accs = [r['accuracy'] for r in fold_results]
                mean_acc = np.mean(accs)
                std_acc = np.std(accs)
                print(f"\n  Mean ± Std: {mean_acc:.4f} ± {std_acc:.4f}")
    
    # Save all results
    with open(os.path.join(Config.RESULTS_DIR, 'all_results_5fold.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    
    return all_results

# ==================== PLOTS WITH STATISTICS ====================
def plot_results(results):
    if not results:
        return
    
    # Organize by method and label fraction
    summary = {}
    for r in results:
        key = (r['pretraining'], r['label_fraction'])
        if key not in summary:
            summary[key] = []
        summary[key].append(r['accuracy'])
    
    # Calculate mean and std
    plot_data = []
    for (method, frac), accs in summary.items():
        plot_data.append({
            'Method': method,
            'Label %': int(frac * 100),
            'Mean Acc': np.mean(accs),
            'Std Acc': np.std(accs),
            'SE': np.std(accs) / np.sqrt(len(accs))  # Standard error
        })
    
    df = pd.DataFrame(plot_data)
    
    # Label efficiency plot WITH ERROR BARS
    plt.figure(figsize=(12, 7))
    colors = {'scratch': 'red', 'imagenet': 'blue', 'mae': 'green', 'moco': 'purple'}
    
    for method in Config.PRETRAINING_METHODS:
        data = df[df['Method'] == method].sort_values('Label %')
        plt.errorbar(data['Label %'], data['Mean Acc'], yerr=data['Std Acc'],
                    marker='o', label=method.upper(), color=colors.get(method, 'black'),
                    linewidth=2, markersize=8, capsize=5, capthick=2)
    
    plt.xlabel('% Training Labels Used', fontsize=14)
    plt.ylabel('Test Accuracy (Mean ± Std)', fontsize=14)
    plt.title('Label Efficiency on INBreast (5-Fold CV)', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 1])
    plt.tight_layout()
    plt.savefig(os.path.join(Config.RESULTS_DIR, 'label_efficiency_5fold.png'), dpi=300)
    print("  ✓ Saved: label_efficiency_5fold.png")
    plt.close()
    
    # Summary table with statistics
    pivot = df.pivot_table(
        index='Label %',
        columns='Method',
        values='Mean Acc',
        aggfunc='first'
    )
    pivot_std = df.pivot_table(
        index='Label %',
        columns='Method',
        values='Std Acc',
        aggfunc='first'
    )
    
    print("\n" + "="*70)
    print("RESULTS TABLE (Mean Accuracy)")
    print("="*70)
    print(pivot.to_string())
    
    print("\n" + "="*70)
    print("RESULTS TABLE (Standard Deviation)")
    print("="*70)
    print(pivot_std.to_string())
    
    # Save both tables
    pivot.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_mean_5fold.csv'))
    pivot_std.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_std_5fold.csv'))
    
    # Combined table for paper
    combined = pd.DataFrame()
    for method in Config.PRETRAINING_METHODS:
        method_data = df[df['Method'] == method].sort_values('Label %')
        combined[method.upper()] = method_data.apply(
            lambda row: f"{row['Mean Acc']:.3f} ± {row['Std Acc']:.3f}", axis=1
        ).values
    combined.index = [f"{int(x)}%" for x in df[df['Method'] == 'scratch'].sort_values('Label %')['Label %']]
    
    print("\n" + "="*70)
    print("COMBINED TABLE (Mean ± Std)")
    print("="*70)
    print(combined.to_string())
    combined.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_combined_5fold.csv'))
    
    # Statistical significance tests
    print("\n" + "="*70)
    print("STATISTICAL SIGNIFICANCE (SSL vs ImageNet)")
    print("="*70)
    
    for frac in Config.LABEL_FRACTIONS:
        print(f"\n{int(frac*100)}% Labels:")
        
        mae_accs = [r['accuracy'] for r in results if r['pretraining'] == 'mae' and r['label_fraction'] == frac]
        imagenet_accs = [r['accuracy'] for r in results if r['pretraining'] == 'imagenet' and r['label_fraction'] == frac]
        
        if len(mae_accs) >= 3 and len(imagenet_accs) >= 3:
            t_stat, p_value = stats.ttest_ind(mae_accs, imagenet_accs)
            print(f"  MAE vs ImageNet: t={t_stat:.3f}, p={p_value:.4f}", end="")
            if p_value < 0.05:
                print(" ***SIGNIFICANT***")
            else:
                print()

# ==================== RUN ====================
if __name__ == "__main__":
    start = time.time()
    
    print("\nStarting 5-fold cross-validation...")
    results = run_all_experiments()
    
    print("\n" + "="*70)
    print("CREATING STATISTICAL PLOTS")
    print("="*70)
    plot_results(results)
    
    total_time = time.time() - start
    print("\n" + "="*70)
    print("5-FOLD CROSS-VALIDATION COMPLETE!")
    print("="*70)
    print(f"Total experiments: {len(results)}")
    print(f"Time: {total_time/3600:.2f} hours")
    print(f"Results: {Config.RESULTS_DIR}/")
    