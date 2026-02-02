"""
5-Fold Cross-Validation on INBreast with Train/Validation Split
Each fold: Train (80%) / Validation (20%) / Test
Includes validation tracking and early stopping
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.models as models
import timm
import pandas as pd
from PIL import Image
import os
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, roc_auc_score, 
                             precision_recall_fscore_support, classification_report,
                             roc_curve, auc)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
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
    RESULTS_DIR = "./results_5fold_with_val"
    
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
    
    # Train/Val split
    TRAIN_VAL_SPLIT = 0.8  # 80% train, 20% validation
    PATIENCE = 10  # Early stopping patience
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NUM_WORKERS = 8

os.makedirs(Config.RESULTS_DIR, exist_ok=True)

print("="*70)
print("5-FOLD CROSS-VALIDATION ON INBREAST WITH VALIDATION SET")
print("="*70)
print(f"Total experiments: {len(Config.PRETRAINING_METHODS) * len(Config.LABEL_FRACTIONS) * Config.NUM_FOLDS}")
print(f"Train/Val/Test split: {int(Config.TRAIN_VAL_SPLIT*100)}/{int((1-Config.TRAIN_VAL_SPLIT)*100)}/Separate")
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

def create_train_val_split(dataset, train_ratio=0.8, random_seed=42):
    """Split dataset into train and validation sets with stratification"""
    # Get all labels
    labels = [dataset[i][1] for i in range(len(dataset))]
    
    # Create indices
    indices = list(range(len(dataset)))
    
    # Stratified split
    train_indices, val_indices = train_test_split(
        indices, 
        train_size=train_ratio, 
        stratify=labels,
        random_state=random_seed
    )
    
    return train_indices, val_indices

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
    total_loss = 0.0
    for images, labels in loader:
        images = images.to(Config.DEVICE, non_blocking=True)
        labels = labels.to(Config.DEVICE, non_blocking=True)
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)

@torch.no_grad()
def evaluate(model, loader, compute_metrics=False):
    """
    Evaluate model on a dataset
    
    Args:
        model: The model to evaluate
        loader: DataLoader
        compute_metrics: If True, compute comprehensive metrics (precision, recall, F1, ROC-AUC)
    
    Returns:
        If compute_metrics=False: acc, avg_loss, preds, labels
        If compute_metrics=True: metrics_dict containing all metrics
    """
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    
    for images, labels in loader:
        images = images.to(Config.DEVICE, non_blocking=True)
        labels_gpu = labels.to(Config.DEVICE, non_blocking=True)
        
        outputs = model(images)
        loss = criterion(outputs, labels_gpu)
        total_loss += loss.item()
        
        # Get predictions and probabilities
        probs = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    acc = accuracy_score(all_labels, all_preds)
    avg_loss = total_loss / len(loader)
    
    if not compute_metrics:
        return acc, avg_loss, all_preds, all_labels
    
    # Compute comprehensive metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )
    
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='weighted', zero_division=0
    )
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
        all_labels, all_preds, average=None, zero_division=0
    )
    
    # ROC-AUC (one-vs-rest for multiclass)
    try:
        # Binarize labels for multiclass ROC-AUC
        y_bin = label_binarize(all_labels, classes=range(Config.NUM_CLASSES))
        
        # Compute ROC-AUC for each class
        roc_auc_per_class = []
        for i in range(Config.NUM_CLASSES):
            if len(np.unique(all_labels)) > 1 and i in all_labels:
                roc_auc_per_class.append(roc_auc_score(y_bin[:, i], all_probs[:, i]))
            else:
                roc_auc_per_class.append(np.nan)
        
        # Macro and weighted average
        valid_aucs = [x for x in roc_auc_per_class if not np.isnan(x)]
        roc_auc_macro = np.mean(valid_aucs) if valid_aucs else 0.0
        
        # Weighted by support
        weights = support_per_class / np.sum(support_per_class)
        roc_auc_weighted = np.sum([auc * w for auc, w in zip(roc_auc_per_class, weights) 
                                    if not np.isnan(auc)])
        
    except Exception as e:
        print(f"      Warning: ROC-AUC computation failed: {e}")
        roc_auc_macro = 0.0
        roc_auc_weighted = 0.0
        roc_auc_per_class = [0.0] * Config.NUM_CLASSES
    
    metrics = {
        'accuracy': float(acc),
        'loss': float(avg_loss),
        'precision_macro': float(precision),
        'recall_macro': float(recall),
        'f1_macro': float(f1),
        'precision_weighted': float(precision_weighted),
        'recall_weighted': float(recall_weighted),
        'f1_weighted': float(f1_weighted),
        'roc_auc_macro': float(roc_auc_macro),
        'roc_auc_weighted': float(roc_auc_weighted),
        'predictions': all_preds.tolist(),
        'labels': all_labels.tolist(),
        'probabilities': all_probs.tolist(),
        'per_class': {
            'precision': precision_per_class.tolist(),
            'recall': recall_per_class.tolist(),
            'f1': f1_per_class.tolist(),
            'support': support_per_class.tolist(),
            'roc_auc': [float(x) if not np.isnan(x) else 0.0 for x in roc_auc_per_class]
        }
    }
    
    return metrics

def train_and_evaluate(model, train_loader, val_loader, test_loader):
    """Train with validation monitoring and early stopping - evaluate test ONLY at the end"""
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
    
    best_val_acc = 0.0
    best_epoch = 0
    best_model_state = None
    patience_counter = 0
    
    training_history = {
        'train_loss': [],
        'val_loss': [],
        'val_acc': []
    }
    
    for epoch in range(Config.EPOCHS):
        # Training
        train_loss = train_epoch(model, train_loader, criterion, optimizer)
        
        # Validation ONLY (no test evaluation during training)
        val_acc, val_loss, _, _ = evaluate(model, val_loader, compute_metrics=False)
        
        scheduler.step()
        
        # Track history
        training_history['train_loss'].append(train_loss)
        training_history['val_loss'].append(val_loss)
        training_history['val_acc'].append(val_acc)
        
        # Save best model based on validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= Config.PATIENCE:
            print(f"      Early stopping at epoch {epoch+1} (best epoch: {best_epoch+1})")
            break
    
    # Load best model and evaluate on test set ONCE with full metrics
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    test_metrics = evaluate(model, test_loader, compute_metrics=True)
    
    return test_metrics, best_val_acc, training_history

# ==================== EXPERIMENT ====================
def run_experiment(pretraining, label_fraction, fold):
    """Run single experiment with train/val/test split"""
    train_csv = os.path.join(Config.INBREAST_SPLIT_DIR, f'train_data_split{fold}.csv')
    test_csv = os.path.join(Config.INBREAST_SPLIT_DIR, f'test_data_split{fold}.csv')
    
    if not (os.path.exists(train_csv) and os.path.exists(test_csv)):
        print(f"      ⚠ Missing CSV for fold {fold}")
        return None
    
    # Create full training dataset
    full_train_dataset = MammogramDataset(
        train_csv, 
        Config.INBREAST_IMG_DIR, 
        transform=get_train_transforms(),
        label_fraction=label_fraction
    )
    
    # Split into train and validation
    train_indices, val_indices = create_train_val_split(
        full_train_dataset, 
        train_ratio=Config.TRAIN_VAL_SPLIT,
        random_seed=42
    )
    
    # Create subset datasets
    train_dataset = Subset(full_train_dataset, train_indices)
    
    # Validation uses test transforms (no augmentation)
    val_base_dataset = MammogramDataset(
        train_csv,
        Config.INBREAST_IMG_DIR,
        transform=get_test_transforms(),
        label_fraction=label_fraction
    )
    val_dataset = Subset(val_base_dataset, val_indices)
    
    # Test dataset (separate)
    test_dataset = MammogramDataset(
        test_csv,
        Config.INBREAST_IMG_DIR,
        transform=get_test_transforms()
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )
    
    # Create and train model
    model = create_model(pretraining).to(Config.DEVICE)
    
    test_metrics, best_val_acc, history = train_and_evaluate(
        model, train_loader, val_loader, test_loader
    )
    
    result = {
        'pretraining': pretraining,
        'label_fraction': float(label_fraction),
        'fold': int(fold),
        'test_accuracy': test_metrics['accuracy'],
        'test_precision_macro': test_metrics['precision_macro'],
        'test_recall_macro': test_metrics['recall_macro'],
        'test_f1_macro': test_metrics['f1_macro'],
        'test_precision_weighted': test_metrics['precision_weighted'],
        'test_recall_weighted': test_metrics['recall_weighted'],
        'test_f1_weighted': test_metrics['f1_weighted'],
        'test_roc_auc_macro': test_metrics['roc_auc_macro'],
        'test_roc_auc_weighted': test_metrics['roc_auc_weighted'],
        'val_accuracy': float(best_val_acc),
        'predictions': test_metrics['predictions'],
        'labels': test_metrics['labels'],
        'probabilities': test_metrics['probabilities'],
        'per_class_metrics': test_metrics['per_class'],
        'n_train': len(train_indices),
        'n_val': len(val_indices),
        'n_test': len(test_dataset),
        'training_history': history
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
                    print(f"→ Val: {result['val_accuracy']:.4f} | Test: {result['test_accuracy']:.4f} | " + 
                          f"F1: {result['test_f1_macro']:.4f} | AUC: {result['test_roc_auc_macro']:.4f}")
            
            # Print fold statistics
            if fold_results:
                test_accs = [r['test_accuracy'] for r in fold_results]
                val_accs = [r['val_accuracy'] for r in fold_results]
                f1_scores = [r['test_f1_macro'] for r in fold_results]
                auc_scores = [r['test_roc_auc_macro'] for r in fold_results]
                
                print(f"\n  Val Acc:  {np.mean(val_accs):.4f} ± {np.std(val_accs):.4f}")
                print(f"  Test Acc: {np.mean(test_accs):.4f} ± {np.std(test_accs):.4f}")
                print(f"  F1-Macro: {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
                print(f"  ROC-AUC:  {np.mean(auc_scores):.4f} ± {np.std(auc_scores):.4f}")
    
    # Save results
    with open(os.path.join(Config.RESULTS_DIR, 'all_results_5fold_with_val.json'), 'w') as f:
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
            summary[key] = {
                'test_acc': [], 'val_acc': [], 'f1_macro': [], 'f1_weighted': [],
                'precision_macro': [], 'recall_macro': [], 
                'roc_auc_macro': [], 'roc_auc_weighted': []
            }
        summary[key]['test_acc'].append(r['test_accuracy'])
        summary[key]['val_acc'].append(r['val_accuracy'])
        summary[key]['f1_macro'].append(r['test_f1_macro'])
        summary[key]['f1_weighted'].append(r['test_f1_weighted'])
        summary[key]['precision_macro'].append(r['test_precision_macro'])
        summary[key]['recall_macro'].append(r['test_recall_macro'])
        summary[key]['roc_auc_macro'].append(r['test_roc_auc_macro'])
        summary[key]['roc_auc_weighted'].append(r['test_roc_auc_weighted'])
    
    # Calculate statistics
    plot_data = []
    for (method, frac), metrics in summary.items():
        plot_data.append({
            'Method': method.upper(),
            'Label %': int(frac * 100),
            'Mean Test Acc': np.mean(metrics['test_acc']),
            'Std Test Acc': np.std(metrics['test_acc']),
            'Mean Val Acc': np.mean(metrics['val_acc']),
            'Std Val Acc': np.std(metrics['val_acc']),
            'Mean F1 Macro': np.mean(metrics['f1_macro']),
            'Std F1 Macro': np.std(metrics['f1_macro']),
            'Mean F1 Weighted': np.mean(metrics['f1_weighted']),
            'Std F1 Weighted': np.std(metrics['f1_weighted']),
            'Mean Precision': np.mean(metrics['precision_macro']),
            'Std Precision': np.std(metrics['precision_macro']),
            'Mean Recall': np.mean(metrics['recall_macro']),
            'Std Recall': np.std(metrics['recall_macro']),
            'Mean ROC-AUC': np.mean(metrics['roc_auc_macro']),
            'Std ROC-AUC': np.std(metrics['roc_auc_macro']),
            'Mean ROC-AUC Weighted': np.mean(metrics['roc_auc_weighted']),
            'Std ROC-AUC Weighted': np.std(metrics['roc_auc_weighted'])
        })
    
    df = pd.DataFrame(plot_data)
    colors = {'SCRATCH': '#e74c3c', 'IMAGENET': '#3498db', 'MAE': '#2ecc71', 'MOCO': '#9b59b6'}
    
    # 1. Test Accuracy plot
    plt.figure(figsize=(12, 7))
    for method in ['SCRATCH', 'IMAGENET', 'MAE', 'MOCO']:
        data = df[df['Method'] == method].sort_values('Label %')
        if len(data) > 0:
            plt.errorbar(data['Label %'], data['Mean Test Acc'], yerr=data['Std Test Acc'],
                        marker='o', label=method, color=colors.get(method, 'black'),
                        linewidth=2.5, markersize=10, capsize=5, capthick=2)
    
    plt.xlabel('% Training Labels Used', fontsize=14, fontweight='bold')
    plt.ylabel('Test Accuracy (Mean ± Std)', fontsize=14, fontweight='bold')
    plt.title('Test Accuracy - 5-Fold CV on INBreast', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12, loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.ylim([0.4, 0.85])
    plt.tight_layout()
    plt.savefig(os.path.join(Config.RESULTS_DIR, 'test_accuracy_5fold.png'), dpi=300)
    plt.close()
    print("  ✓ Saved: test_accuracy_5fold.png")
    
    # 2. F1-Score (Macro) plot
    plt.figure(figsize=(12, 7))
    for method in ['SCRATCH', 'IMAGENET', 'MAE', 'MOCO']:
        data = df[df['Method'] == method].sort_values('Label %')
        if len(data) > 0:
            plt.errorbar(data['Label %'], data['Mean F1 Macro'], yerr=data['Std F1 Macro'],
                        marker='s', label=method, color=colors.get(method, 'black'),
                        linewidth=2.5, markersize=10, capsize=5, capthick=2)
    
    plt.xlabel('% Training Labels Used', fontsize=14, fontweight='bold')
    plt.ylabel('F1-Score Macro (Mean ± Std)', fontsize=14, fontweight='bold')
    plt.title('F1-Score (Macro) - 5-Fold CV on INBreast', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12, loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.ylim([0.3, 0.8])
    plt.tight_layout()
    plt.savefig(os.path.join(Config.RESULTS_DIR, 'f1_macro_5fold.png'), dpi=300)
    plt.close()
    print("  ✓ Saved: f1_macro_5fold.png")
    
    # 3. ROC-AUC (Macro) plot
    plt.figure(figsize=(12, 7))
    for method in ['SCRATCH', 'IMAGENET', 'MAE', 'MOCO']:
        data = df[df['Method'] == method].sort_values('Label %')
        if len(data) > 0:
            plt.errorbar(data['Label %'], data['Mean ROC-AUC'], yerr=data['Std ROC-AUC'],
                        marker='D', label=method, color=colors.get(method, 'black'),
                        linewidth=2.5, markersize=10, capsize=5, capthick=2)
    
    plt.xlabel('% Training Labels Used', fontsize=14, fontweight='bold')
    plt.ylabel('ROC-AUC Macro (Mean ± Std)', fontsize=14, fontweight='bold')
    plt.title('ROC-AUC (Macro) - 5-Fold CV on INBreast', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12, loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.ylim([0.5, 0.95])
    plt.tight_layout()
    plt.savefig(os.path.join(Config.RESULTS_DIR, 'roc_auc_macro_5fold.png'), dpi=300)
    plt.close()
    print("  ✓ Saved: roc_auc_macro_5fold.png")
    
    # 4. Precision-Recall-F1 comparison (100% labels only)
    full_label_df = df[df['Label %'] == 100]
    if len(full_label_df) > 0:
        fig, ax = plt.subplots(figsize=(12, 7))
        x = np.arange(len(full_label_df))
        width = 0.25
        
        methods = full_label_df['Method'].tolist()
        precision = full_label_df['Mean Precision'].tolist()
        recall = full_label_df['Mean Recall'].tolist()
        f1 = full_label_df['Mean F1 Macro'].tolist()
        
        ax.bar(x - width, precision, width, label='Precision', alpha=0.8)
        ax.bar(x, recall, width, label='Recall', alpha=0.8)
        ax.bar(x + width, f1, width, label='F1-Score', alpha=0.8)
        
        ax.set_xlabel('Method', fontsize=14, fontweight='bold')
        ax.set_ylabel('Score', fontsize=14, fontweight='bold')
        ax.set_title('Precision, Recall, F1 Comparison (100% Labels)', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(methods)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim([0, 1])
        
        plt.tight_layout()
        plt.savefig(os.path.join(Config.RESULTS_DIR, 'precision_recall_f1_comparison.png'), dpi=300)
        plt.close()
        print("  ✓ Saved: precision_recall_f1_comparison.png")
    
    # 5. All metrics combined (100% labels)
    full_label_df_sorted = full_label_df.sort_values('Mean Test Acc', ascending=False)
    if len(full_label_df_sorted) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Accuracy
        axes[0, 0].bar(full_label_df_sorted['Method'], full_label_df_sorted['Mean Test Acc'], 
                      yerr=full_label_df_sorted['Std Test Acc'], capsize=5, alpha=0.8,
                      color=[colors.get(m, 'gray') for m in full_label_df_sorted['Method']])
        axes[0, 0].set_ylabel('Accuracy', fontweight='bold')
        axes[0, 0].set_title('Test Accuracy', fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        axes[0, 0].set_ylim([0.4, 0.85])
        
        # F1-Score
        axes[0, 1].bar(full_label_df_sorted['Method'], full_label_df_sorted['Mean F1 Macro'], 
                      yerr=full_label_df_sorted['Std F1 Macro'], capsize=5, alpha=0.8,
                      color=[colors.get(m, 'gray') for m in full_label_df_sorted['Method']])
        axes[0, 1].set_ylabel('F1-Score (Macro)', fontweight='bold')
        axes[0, 1].set_title('F1-Score', fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        axes[0, 1].set_ylim([0.3, 0.8])
        
        # ROC-AUC
        axes[1, 0].bar(full_label_df_sorted['Method'], full_label_df_sorted['Mean ROC-AUC'], 
                      yerr=full_label_df_sorted['Std ROC-AUC'], capsize=5, alpha=0.8,
                      color=[colors.get(m, 'gray') for m in full_label_df_sorted['Method']])
        axes[1, 0].set_ylabel('ROC-AUC (Macro)', fontweight='bold')
        axes[1, 0].set_title('ROC-AUC', fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        axes[1, 0].set_ylim([0.5, 0.95])
        
        # Precision & Recall
        x = np.arange(len(full_label_df_sorted))
        width = 0.35
        axes[1, 1].bar(x - width/2, full_label_df_sorted['Mean Precision'], width, 
                      label='Precision', alpha=0.8)
        axes[1, 1].bar(x + width/2, full_label_df_sorted['Mean Recall'], width, 
                      label='Recall', alpha=0.8)
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(full_label_df_sorted['Method'])
        axes[1, 1].set_ylabel('Score', fontweight='bold')
        axes[1, 1].set_title('Precision & Recall', fontweight='bold')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        axes[1, 1].set_ylim([0.3, 0.8])
        
        plt.tight_layout()
        plt.savefig(os.path.join(Config.RESULTS_DIR, 'all_metrics_summary_100pct.png'), dpi=300)
        plt.close()
        print("  ✓ Saved: all_metrics_summary_100pct.png")
    
    # 6. Validation vs Test comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.ravel()
    
    for idx, method in enumerate(['SCRATCH', 'IMAGENET', 'MAE', 'MOCO']):
        data = df[df['Method'] == method].sort_values('Label %')
        if len(data) > 0:
            ax = axes[idx]
            x = data['Label %']
            
            ax.errorbar(x, data['Mean Val Acc'], yerr=data['Std Val Acc'],
                       marker='s', label='Validation', color='orange',
                       linewidth=2, markersize=8, capsize=4, alpha=0.8)
            ax.errorbar(x, data['Mean Test Acc'], yerr=data['Std Test Acc'],
                       marker='o', label='Test', color=colors.get(method, 'black'),
                       linewidth=2, markersize=8, capsize=4)
            
            ax.set_xlabel('% Training Labels Used', fontsize=11, fontweight='bold')
            ax.set_ylabel('Accuracy (Mean ± Std)', fontsize=11, fontweight='bold')
            ax.set_title(f'{method}', fontsize=13, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_ylim([0.4, 0.85])
    
    plt.tight_layout()
    plt.savefig(os.path.join(Config.RESULTS_DIR, 'val_vs_test_comparison.png'), dpi=300)
    plt.close()
    print("  ✓ Saved: val_vs_test_comparison.png")
    
    # 7. Summary tables
    # Test Accuracy
    pivot_test_acc_mean = df.pivot_table(index='Label %', columns='Method', values='Mean Test Acc')
    pivot_test_acc_std = df.pivot_table(index='Label %', columns='Method', values='Std Test Acc')
    
    # F1-Score
    pivot_f1_mean = df.pivot_table(index='Label %', columns='Method', values='Mean F1 Macro')
    pivot_f1_std = df.pivot_table(index='Label %', columns='Method', values='Std F1 Macro')
    
    # ROC-AUC
    pivot_auc_mean = df.pivot_table(index='Label %', columns='Method', values='Mean ROC-AUC')
    pivot_auc_std = df.pivot_table(index='Label %', columns='Method', values='Std ROC-AUC')
    
    # Precision
    pivot_prec_mean = df.pivot_table(index='Label %', columns='Method', values='Mean Precision')
    pivot_prec_std = df.pivot_table(index='Label %', columns='Method', values='Std Precision')
    
    # Recall
    pivot_rec_mean = df.pivot_table(index='Label %', columns='Method', values='Mean Recall')
    pivot_rec_std = df.pivot_table(index='Label %', columns='Method', values='Std Recall')
    
    print("\n" + "="*70)
    print("TEST ACCURACY - MEAN ± STD")
    print("="*70)
    print(pivot_test_acc_mean.to_string())
    
    print("\n" + "="*70)
    print("F1-SCORE (MACRO) - MEAN ± STD")
    print("="*70)
    print(pivot_f1_mean.to_string())
    
    print("\n" + "="*70)
    print("ROC-AUC (MACRO) - MEAN ± STD")
    print("="*70)
    print(pivot_auc_mean.to_string())
    
    print("\n" + "="*70)
    print("PRECISION (MACRO) - MEAN ± STD")
    print("="*70)
    print(pivot_prec_mean.to_string())
    
    print("\n" + "="*70)
    print("RECALL (MACRO) - MEAN ± STD")
    print("="*70)
    print(pivot_rec_mean.to_string())
    
    # Save tables
    pivot_test_acc_mean.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_test_accuracy_mean.csv'))
    pivot_test_acc_std.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_test_accuracy_std.csv'))
    pivot_f1_mean.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_f1_macro_mean.csv'))
    pivot_f1_std.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_f1_macro_std.csv'))
    pivot_auc_mean.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_roc_auc_macro_mean.csv'))
    pivot_auc_std.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_roc_auc_macro_std.csv'))
    pivot_prec_mean.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_precision_macro_mean.csv'))
    pivot_rec_mean.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_recall_macro_mean.csv'))
    
    # 8. Combined metrics table (100% labels)
    full_label_combined = full_label_df[['Method', 'Mean Test Acc', 'Std Test Acc', 
                                         'Mean F1 Macro', 'Std F1 Macro',
                                         'Mean ROC-AUC', 'Std ROC-AUC',
                                         'Mean Precision', 'Mean Recall']].copy()
    
    full_label_combined['Accuracy'] = full_label_combined.apply(
        lambda x: f"{x['Mean Test Acc']:.3f}±{x['Std Test Acc']:.3f}", axis=1)
    full_label_combined['F1-Score'] = full_label_combined.apply(
        lambda x: f"{x['Mean F1 Macro']:.3f}±{x['Std F1 Macro']:.3f}", axis=1)
    full_label_combined['ROC-AUC'] = full_label_combined.apply(
        lambda x: f"{x['Mean ROC-AUC']:.3f}±{x['Std ROC-AUC']:.3f}", axis=1)
    full_label_combined['Precision'] = full_label_combined['Mean Precision'].apply(lambda x: f"{x:.3f}")
    full_label_combined['Recall'] = full_label_combined['Mean Recall'].apply(lambda x: f"{x:.3f}")
    
    full_label_final = full_label_combined[['Method', 'Accuracy', 'F1-Score', 'ROC-AUC', 
                                            'Precision', 'Recall']].set_index('Method')
    
    print("\n" + "="*70)
    print("ALL METRICS SUMMARY (100% Labels)")
    print("="*70)
    print(full_label_final.to_string())
    full_label_final.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_all_metrics_100pct.csv'))
    
    # 9. Statistical significance (multiple metrics)
    print("\n" + "="*70)
    print("STATISTICAL SIGNIFICANCE - PAIRED T-TESTS")
    print("="*70)
    
    for frac in Config.LABEL_FRACTIONS:
        print(f"\n{int(frac*100)}% Labels:")
        
        # Get metrics for each method
        method_metrics = {}
        for method in Config.PRETRAINING_METHODS:
            method_results = [r for r in results 
                            if r['pretraining'] == method and r['label_fraction'] == frac]
            if len(method_results) == Config.NUM_FOLDS:
                method_metrics[method] = {
                    'accuracy': [r['test_accuracy'] for r in method_results],
                    'f1': [r['test_f1_macro'] for r in method_results],
                    'auc': [r['test_roc_auc_macro'] for r in method_results]
                }
        
        # Compare SSL methods vs ImageNet
        if 'imagenet' in method_metrics:
            for ssl_method in ['mae', 'moco']:
                if ssl_method in method_metrics:
                    # Accuracy
                    t_stat, p_value = stats.ttest_rel(
                        method_metrics[ssl_method]['accuracy'], 
                        method_metrics['imagenet']['accuracy']
                    )
                    mean_diff = np.mean(method_metrics[ssl_method]['accuracy']) - \
                               np.mean(method_metrics['imagenet']['accuracy'])
                    sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""
                    print(f"  {ssl_method.upper()} vs ImageNet (Accuracy): Δ={mean_diff:+.4f}, p={p_value:.4f} {sig}")
                    
                    # F1-Score
                    t_stat, p_value = stats.ttest_rel(
                        method_metrics[ssl_method]['f1'], 
                        method_metrics['imagenet']['f1']
                    )
                    mean_diff = np.mean(method_metrics[ssl_method]['f1']) - \
                               np.mean(method_metrics['imagenet']['f1'])
                    sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""
                    print(f"  {ssl_method.upper()} vs ImageNet (F1-Score): Δ={mean_diff:+.4f}, p={p_value:.4f} {sig}")
                    
                    # ROC-AUC
                    t_stat, p_value = stats.ttest_rel(
                        method_metrics[ssl_method]['auc'], 
                        method_metrics['imagenet']['auc']
                    )
                    mean_diff = np.mean(method_metrics[ssl_method]['auc']) - \
                               np.mean(method_metrics['imagenet']['auc'])
                    sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""
                    print(f"  {ssl_method.upper()} vs ImageNet (ROC-AUC):  Δ={mean_diff:+.4f}, p={p_value:.4f} {sig}")
    
    # 10. Confusion matrices (100% labels only, test set)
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
                axes[i].set_title(f'{method.upper()} (Test Acc: {acc:.3f})', fontweight='bold')
                axes[i].set_xlabel('Predicted')
                axes[i].set_ylabel('True')
        
        plt.tight_layout()
        plt.savefig(os.path.join(Config.RESULTS_DIR, 'confusion_matrices_test.png'), dpi=300)
        plt.close()
        print("  ✓ Saved: confusion_matrices_test.png")
    
    # 11. Per-class metrics table (100% labels)
    print("\n" + "="*70)
    print("PER-CLASS METRICS (100% Labels) - Averaged Across Folds")
    print("="*70)
    
    for method in Config.PRETRAINING_METHODS:
        method_results = [r for r in full_label_results if r['pretraining'] == method]
        if method_results:
            # Average per-class metrics across folds
            n_folds = len(method_results)
            per_class_avg = {
                'precision': np.zeros(Config.NUM_CLASSES),
                'recall': np.zeros(Config.NUM_CLASSES),
                'f1': np.zeros(Config.NUM_CLASSES),
                'roc_auc': np.zeros(Config.NUM_CLASSES)
            }
            
            for r in method_results:
                per_class_avg['precision'] += np.array(r['per_class_metrics']['precision'])
                per_class_avg['recall'] += np.array(r['per_class_metrics']['recall'])
                per_class_avg['f1'] += np.array(r['per_class_metrics']['f1'])
                per_class_avg['roc_auc'] += np.array(r['per_class_metrics']['roc_auc'])
            
            for key in per_class_avg:
                per_class_avg[key] /= n_folds
            
            print(f"\n{method.upper()}:")
            per_class_df = pd.DataFrame({
                'Class': [f'Class {i+1}' for i in range(Config.NUM_CLASSES)],
                'Precision': per_class_avg['precision'],
                'Recall': per_class_avg['recall'],
                'F1-Score': per_class_avg['f1'],
                'ROC-AUC': per_class_avg['roc_auc']
            })
            print(per_class_df.to_string(index=False))
    
    print("\n  ✓ All visualizations and tables saved!")

    if not results:
        return
    
    # Organize data
    summary = {}
    for r in results:
        key = (r['pretraining'], r['label_fraction'])
        if key not in summary:
            summary[key] = {'test': [], 'val': []}
        summary[key]['test'].append(r['test_accuracy'])
        summary[key]['val'].append(r['val_accuracy'])
    
    # Calculate statistics
    plot_data = []
    for (method, frac), accs in summary.items():
        plot_data.append({
            'Method': method.upper(),
            'Label %': int(frac * 100),
            'Mean Test Acc': np.mean(accs['test']),
            'Std Test Acc': np.std(accs['test']),
            'Mean Val Acc': np.mean(accs['val']),
            'Std Val Acc': np.std(accs['val']),
            'SE Test': np.std(accs['test']) / np.sqrt(len(accs['test'])),
            'SE Val': np.std(accs['val']) / np.sqrt(len(accs['val']))
        })
    
    df = pd.DataFrame(plot_data)
    
    # 1. Label efficiency plot with error bars (Test Accuracy)
    plt.figure(figsize=(12, 7))
    colors = {'SCRATCH': '#e74c3c', 'IMAGENET': '#3498db', 'MAE': '#2ecc71', 'MOCO': '#9b59b6'}
    
    for method in ['SCRATCH', 'IMAGENET', 'MAE', 'MOCO']:
        data = df[df['Method'] == method].sort_values('Label %')
        if len(data) > 0:
            plt.errorbar(data['Label %'], data['Mean Test Acc'], yerr=data['Std Test Acc'],
                        marker='o', label=method, color=colors.get(method, 'black'),
                        linewidth=2.5, markersize=10, capsize=5, capthick=2)
    
    plt.xlabel('% Training Labels Used', fontsize=14, fontweight='bold')
    plt.ylabel('Test Accuracy (Mean ± Std)', fontsize=14, fontweight='bold')
    plt.title('Label Efficiency on INBreast (5-Fold CV with Validation)', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12, loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.ylim([0.4, 0.8])
    plt.tight_layout()
    plt.savefig(os.path.join(Config.RESULTS_DIR, 'label_efficiency_test_5fold.png'), dpi=300)
    plt.close()
    print("  ✓ Saved: label_efficiency_test_5fold.png")
    
    # 2. Validation vs Test comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.ravel()
    
    for idx, method in enumerate(['SCRATCH', 'IMAGENET', 'MAE', 'MOCO']):
        data = df[df['Method'] == method].sort_values('Label %')
        if len(data) > 0:
            ax = axes[idx]
            x = data['Label %']
            
            ax.errorbar(x, data['Mean Val Acc'], yerr=data['Std Val Acc'],
                       marker='s', label='Validation', color='orange',
                       linewidth=2, markersize=8, capsize=4, alpha=0.8)
            ax.errorbar(x, data['Mean Test Acc'], yerr=data['Std Test Acc'],
                       marker='o', label='Test', color=colors.get(method, 'black'),
                       linewidth=2, markersize=8, capsize=4)
            
            ax.set_xlabel('% Training Labels Used', fontsize=11, fontweight='bold')
            ax.set_ylabel('Accuracy (Mean ± Std)', fontsize=11, fontweight='bold')
            ax.set_title(f'{method}', fontsize=13, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_ylim([0.4, 0.8])
    
    plt.tight_layout()
    plt.savefig(os.path.join(Config.RESULTS_DIR, 'val_vs_test_comparison.png'), dpi=300)
    plt.close()
    print("  ✓ Saved: val_vs_test_comparison.png")
    
    # 3. Summary tables
    pivot_test_mean = df.pivot_table(index='Label %', columns='Method', values='Mean Test Acc')
    pivot_test_std = df.pivot_table(index='Label %', columns='Method', values='Std Test Acc')
    pivot_val_mean = df.pivot_table(index='Label %', columns='Method', values='Mean Val Acc')
    pivot_val_std = df.pivot_table(index='Label %', columns='Method', values='Std Val Acc')
    
    print("\n" + "="*70)
    print("TEST ACCURACY - MEAN")
    print("="*70)
    print(pivot_test_mean.to_string())
    
    print("\n" + "="*70)
    print("TEST ACCURACY - STANDARD DEVIATION")
    print("="*70)
    print(pivot_test_std.to_string())
    
    print("\n" + "="*70)
    print("VALIDATION ACCURACY - MEAN")
    print("="*70)
    print(pivot_val_mean.to_string())
    
    print("\n" + "="*70)
    print("VALIDATION ACCURACY - STANDARD DEVIATION")
    print("="*70)
    print(pivot_val_std.to_string())
    
    # Save tables
    pivot_test_mean.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_test_mean.csv'))
    pivot_test_std.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_test_std.csv'))
    pivot_val_mean.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_val_mean.csv'))
    pivot_val_std.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_val_std.csv'))
    
    # 4. Combined table (Test)
    combined_test = pd.DataFrame()
    for method in ['SCRATCH', 'IMAGENET', 'MAE', 'MOCO']:
        method_data = df[df['Method'] == method].sort_values('Label %')
        if len(method_data) > 0:
            combined_test[method] = method_data.apply(
                lambda row: f"{row['Mean Test Acc']:.3f}±{row['Std Test Acc']:.3f}", axis=1
            ).values
    
    combined_test.index = [f"{int(x)}%" for x in df['Label %'].unique()]
    
    print("\n" + "="*70)
    print("TEST ACCURACY - COMBINED TABLE (Mean ± Std)")
    print("="*70)
    print(combined_test.to_string())
    combined_test.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_test_combined.csv'))
    
    # 5. Combined table (Validation)
    combined_val = pd.DataFrame()
    for method in ['SCRATCH', 'IMAGENET', 'MAE', 'MOCO']:
        method_data = df[df['Method'] == method].sort_values('Label %')
        if len(method_data) > 0:
            combined_val[method] = method_data.apply(
                lambda row: f"{row['Mean Val Acc']:.3f}±{row['Std Val Acc']:.3f}", axis=1
            ).values
    
    combined_val.index = [f"{int(x)}%" for x in df['Label %'].unique()]
    
    print("\n" + "="*70)
    print("VALIDATION ACCURACY - COMBINED TABLE (Mean ± Std)")
    print("="*70)
    print(combined_val.to_string())
    combined_val.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_val_combined.csv'))
    
    # 6. Statistical significance (Test Accuracy)
    print("\n" + "="*70)
    print("STATISTICAL SIGNIFICANCE - TEST ACCURACY (Paired t-test)")
    print("="*70)
    
    for frac in Config.LABEL_FRACTIONS:
        print(f"\n{int(frac*100)}% Labels:")
        
        # Get accuracies for each method
        method_accs = {}
        for method in Config.PRETRAINING_METHODS:
            accs = [r['test_accuracy'] for r in results 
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
    
    # 7. Confusion matrices (100% labels only, test set)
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
                axes[i].set_title(f'{method.upper()} (Test Acc: {acc:.3f})', fontweight='bold')
                axes[i].set_xlabel('Predicted')
                axes[i].set_ylabel('True')
        
        plt.tight_layout()
        plt.savefig(os.path.join(Config.RESULTS_DIR, 'confusion_matrices_test.png'), dpi=300)
        plt.close()
        print("  ✓ Saved: confusion_matrices_test.png")

# ==================== RUN ====================
if __name__ == "__main__":
    start = time.time()
    
    print("\nStarting 5-fold cross-validation with validation set...")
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