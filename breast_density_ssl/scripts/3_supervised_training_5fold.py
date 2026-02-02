"""
5-Fold Cross-Validation on INBreast
60 experiments: 4 methods × 3 label fractions × 5 folds
Includes statistical significance testing
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import timm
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
    EPOCHS = 50
    BASE_LR = 1e-3
    MIN_LR = 1e-5
    WEIGHT_DECAY = 1e-4
    LABEL_SMOOTHING = 0.1
    
    NUM_CLASSES = 4
    LABEL_FRACTIONS = [0.25, 0.50, 1.0]
    PRETRAINING_METHODS = ['scratch', 'imagenet', 'mae', 'moco']
    NUM_FOLDS = 5
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NUM_WORKERS = 8

os.makedirs(Config.RESULTS_DIR, exist_ok=True)

print("="*70)
print("5-FOLD CROSS-VALIDATION ON INBREAST")
print("="*70)
print(f"Total experiments: {len(Config.PRETRAINING_METHODS) * len(Config.LABEL_FRACTIONS) * Config.NUM_FOLDS}")
print(f"Device: {Config.DEVICE}")

# ==================== TRANSFORMS ====================
def get_train_transforms():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(448),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(5),
        transforms.RandomApply([transforms.ColorJitter(brightness=0.10, contrast=0.10)], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def get_test_transforms():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(448),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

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
        label = int(row['label']) - 1  # 1-4 -> 0-3
        
        if self.transform:
            img = self.transform(img)
        
        return img, label

# ==================== MODEL ====================
def load_ssl_weights(model, ssl_path):
    """Load SSL weights into timm model"""
    state = torch.load(ssl_path, map_location="cpu")
    if isinstance(state, dict) and "encoder_state" in state:
        state = state["encoder_state"]

    model_dict = model.state_dict()
    pretrained = {k: v for k, v in state.items() if k in model_dict and not k.startswith("fc.")}
    model_dict.update(pretrained)
    model.load_state_dict(model_dict)
    
    num_loaded = len(pretrained)
    if num_loaded > 0:
        print(f"      ✓ Loaded {num_loaded} SSL weights")
    return num_loaded

def create_model(pretraining='scratch'):
    """Create model with specified pretraining"""
    if pretraining == 'scratch':
        model = timm.create_model("resnet50", pretrained=False, num_classes=Config.NUM_CLASSES)
    
    elif pretraining == 'imagenet':
        model = timm.create_model("resnet50", pretrained=True, num_classes=Config.NUM_CLASSES)
    
    elif pretraining == 'mae':
        model = timm.create_model("resnet50", pretrained=False, num_classes=Config.NUM_CLASSES)
        ckpt = os.path.join(Config.SSL_CHECKPOINT_DIR, 'mae_resnet50_final.pth')
        if os.path.exists(ckpt):
            load_ssl_weights(model, ckpt)
        else:
            print(f"      ⚠ MAE checkpoint not found, using scratch")
    
    elif pretraining == 'moco':
        model = timm.create_model("resnet50", pretrained=False, num_classes=Config.NUM_CLASSES)
        ckpt = os.path.join(Config.SSL_CHECKPOINT_DIR, 'moco_resnet50_final.pth')
        if os.path.exists(ckpt):
            load_ssl_weights(model, ckpt)
        else:
            print(f"      ⚠ MoCo checkpoint not found, using scratch")
    
    return model

# ==================== TRAINING ====================
def train_epoch(model, loader, criterion, optimizer):
    model.train()
    for images, labels in loader:
        images = images.to(Config.DEVICE, non_blocking=True)
        labels = labels.to(Config.DEVICE, non_blocking=True)
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    
    for images, labels in loader:
        images = images.to(Config.DEVICE, non_blocking=True)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
    
    acc = accuracy_score(all_labels, all_preds)
    return acc, all_preds, all_labels

def train_and_evaluate(model, train_loader, test_loader):
    criterion = nn.CrossEntropyLoss(label_smoothing=Config.LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=Config.BASE_LR,
        weight_decay=Config.WEIGHT_DECAY,
        betas=(0.9, 0.999),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=Config.EPOCHS, eta_min=Config.MIN_LR
    )
    
    best_acc = 0.0
    best_preds, best_labels = None, None
    
    for epoch in range(Config.EPOCHS):
        train_epoch(model, train_loader, criterion, optimizer)
        test_acc, test_preds, test_labels = evaluate(model, test_loader)
        scheduler.step()
        
        if test_acc > best_acc:
            best_acc = test_acc
            best_preds = test_preds
            best_labels = test_labels
    
    return best_acc, best_preds, best_labels

# ==================== EXPERIMENT ====================
def run_experiment(pretraining, label_fraction, fold):
    """Run single experiment"""
    train_csv = os.path.join(Config.INBREAST_SPLIT_DIR, f'train_data_split{fold}.csv')
    test_csv = os.path.join(Config.INBREAST_SPLIT_DIR, f'test_data_split{fold}.csv')
    
    if not (os.path.exists(train_csv) and os.path.exists(test_csv)):
        print(f"      ⚠ Missing CSV for fold {fold}")
        return None
    
    # Create datasets
    train_dataset = MammogramDataset(train_csv, Config.INBREAST_IMG_DIR, 
                                     get_train_transforms(), label_fraction)
    test_dataset = MammogramDataset(test_csv, Config.INBREAST_IMG_DIR, 
                                    get_test_transforms(), 1.0)
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, 
                             num_workers=Config.NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False,
                            num_workers=Config.NUM_WORKERS, pin_memory=True)
    
    # Create and train model
    model = create_model(pretraining).to(Config.DEVICE)
    
    best_acc, preds, labels = train_and_evaluate(model, train_loader, test_loader)
    
    result = {
        'pretraining': pretraining,
        'label_fraction': float(label_fraction),
        'fold': int(fold),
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
    
    start_time = time.time()
    
    for pretraining in Config.PRETRAINING_METHODS:
        for label_frac in Config.LABEL_FRACTIONS:
            print(f"\n{'='*70}")
            print(f"{pretraining.upper()} | {int(label_frac*100)}% labels")
            print(f"{'='*70}")
            
            fold_results = []
            
            for fold in range(Config.NUM_FOLDS):
                current += 1
                elapsed = time.time() - start_time
                avg_time_per_exp = elapsed / current if current > 0 else 0
                eta = avg_time_per_exp * (total - current)
                
                print(f"  Fold {fold} ({current}/{total}) | ETA: {eta/60:.0f}min ", end="")
                
                result = run_experiment(pretraining, label_frac, fold)
                
                if result:
                    fold_results.append(result)
                    all_results.append(result)
                    print(f"→ Acc: {result['accuracy']:.4f}")
            
            # Print fold statistics
            if fold_results:
                accs = [r['accuracy'] for r in fold_results]
                print(f"\n  Mean ± Std: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
    
    # Save results
    with open(os.path.join(Config.RESULTS_DIR, 'all_results_5fold.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    
    return all_results

# ==================== VISUALIZATION ====================
def plot_results(results):
    if not results:
        return
    
    # Organize data
    summary = {}
    for r in results:
        key = (r['pretraining'], r['label_fraction'])
        if key not in summary:
            summary[key] = []
        summary[key].append(r['accuracy'])
    
    # Calculate statistics
    plot_data = []
    for (method, frac), accs in summary.items():
        plot_data.append({
            'Method': method.upper(),
            'Label %': int(frac * 100),
            'Mean Acc': np.mean(accs),
            'Std Acc': np.std(accs),
            'SE': np.std(accs) / np.sqrt(len(accs))
        })
    
    df = pd.DataFrame(plot_data)
    
    # 1. Label efficiency plot with error bars
    plt.figure(figsize=(12, 7))
    colors = {'SCRATCH': '#e74c3c', 'IMAGENET': '#3498db', 'MAE': '#2ecc71', 'MOCO': '#9b59b6'}
    
    for method in ['SCRATCH', 'IMAGENET', 'MAE', 'MOCO']:
        data = df[df['Method'] == method].sort_values('Label %')
        if len(data) > 0:
            plt.errorbar(data['Label %'], data['Mean Acc'], yerr=data['Std Acc'],
                        marker='o', label=method, color=colors.get(method, 'black'),
                        linewidth=2.5, markersize=10, capsize=5, capthick=2)
    
    plt.xlabel('% Training Labels Used', fontsize=14, fontweight='bold')
    plt.ylabel('Test Accuracy (Mean ± Std)', fontsize=14, fontweight='bold')
    plt.title('Label Efficiency on INBreast (5-Fold CV)', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12, loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.ylim([0.4, 0.8])
    plt.tight_layout()
    plt.savefig(os.path.join(Config.RESULTS_DIR, 'label_efficiency_5fold.png'), dpi=300)
    plt.close()
    print("  ✓ Saved: label_efficiency_5fold.png")
    
    # 2. Summary tables
    pivot_mean = df.pivot_table(index='Label %', columns='Method', values='Mean Acc')
    pivot_std = df.pivot_table(index='Label %', columns='Method', values='Std Acc')
    
    print("\n" + "="*70)
    print("MEAN ACCURACY")
    print("="*70)
    print(pivot_mean.to_string())
    
    print("\n" + "="*70)
    print("STANDARD DEVIATION")
    print("="*70)
    print(pivot_std.to_string())
    
    # Save tables
    pivot_mean.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_mean_5fold.csv'))
    pivot_std.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_std_5fold.csv'))
    
    # 3. Combined table
    combined = pd.DataFrame()
    for method in ['SCRATCH', 'IMAGENET', 'MAE', 'MOCO']:
        method_data = df[df['Method'] == method].sort_values('Label %')
        if len(method_data) > 0:
            combined[method] = method_data.apply(
                lambda row: f"{row['Mean Acc']:.3f}±{row['Std Acc']:.3f}", axis=1
            ).values
    
    combined.index = [f"{int(x)}%" for x in df['Label %'].unique()]
    
    print("\n" + "="*70)
    print("COMBINED TABLE (Mean ± Std)")
    print("="*70)
    print(combined.to_string())
    combined.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_combined_5fold.csv'))
    
    # 4. Statistical significance
    print("\n" + "="*70)
    print("STATISTICAL SIGNIFICANCE (Paired t-test)")
    print("="*70)
    
    for frac in Config.LABEL_FRACTIONS:
        print(f"\n{int(frac*100)}% Labels:")
        
        # Get accuracies for each method
        method_accs = {}
        for method in Config.PRETRAINING_METHODS:
            accs = [r['accuracy'] for r in results 
                   if r['pretraining'] == method and r['label_fraction'] == frac]
            if len(accs) == Config.NUM_FOLDS:
                method_accs[method] = accs
        
        # Compare SSL methods vs ImageNet
        if 'imagenet' in method_accs:
            for ssl_method in ['mae', 'moco']:
                if ssl_method in method_accs:
                    t_stat, p_value = stats.ttest_rel(method_accs[ssl_method], 
                                                       method_accs['imagenet'])
                    mean_diff = np.mean(method_accs[ssl_method]) - np.mean(method_accs['imagenet'])
                    sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""
                    print(f"  {ssl_method.upper()} vs ImageNet: Δ={mean_diff:+.4f}, p={p_value:.4f} {sig}")
    
    # 5. Confusion matrices (100% labels only)
    full_label_results = [r for r in results if r['label_fraction'] == 1.0]
    
    if full_label_results:
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        axes = axes.ravel()
        
        for i, method in enumerate(['scratch', 'imagenet', 'mae', 'moco']):
            method_results = [r for r in full_label_results if r['pretraining'] == method]
            
            if method_results:
                # Aggregate confusion matrix across folds
                all_preds = []
                all_labels = []
                for r in method_results:
                    all_preds.extend(r['predictions'])
                    all_labels.extend(r['labels'])
                
                cm = confusion_matrix(all_labels, all_preds)
                acc = accuracy_score(all_labels, all_preds)
                
                sns.heatmap(cm, annot=True, fmt='d', ax=axes[i], cmap='Blues',
                           xticklabels=range(1,5), yticklabels=range(1,5))
                axes[i].set_title(f'{method.upper()} (Acc: {acc:.3f})', fontweight='bold')
                axes[i].set_xlabel('Predicted')
                axes[i].set_ylabel('True')
        
        plt.tight_layout()
        plt.savefig(os.path.join(Config.RESULTS_DIR, 'confusion_matrices_5fold.png'), dpi=300)
        plt.close()
        print("  ✓ Saved: confusion_matrices_5fold.png")

# ==================== RUN ====================
if __name__ == "__main__":
    start = time.time()
    
    print("\nStarting 5-fold cross-validation...")
    results = run_all_experiments()
    
    print("\n" + "="*70)
    print("CREATING PLOTS AND STATISTICS")
    print("="*70)
    plot_results(results)
    
    total_time = time.time() - start
    print("\n" + "="*70)
    print("✓ 5-FOLD CROSS-VALIDATION COMPLETE!")
    print("="*70)
    print(f"Total experiments: {len(results)}")
    print(f"Time: {total_time/3600:.2f} hours")
    print(f"Results: {Config.RESULTS_DIR}/")
