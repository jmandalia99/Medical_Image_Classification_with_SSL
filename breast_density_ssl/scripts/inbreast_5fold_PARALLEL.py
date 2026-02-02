"""
CORRECTED VERSION - 5-Fold Cross-Validation on INBreast
✅ Image size: 448x448 (proper resolution for mammography)
✅ Mammography-specific normalization (mean=0.1778, std=0.2638)
✅ Matches SSL pretraining settings
Settings: 50 epochs, patience 10, mixed precision, batch size 32
Optimized for 8 GPU parallel execution
Expected time: 45-60 min for 60 experiments
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader, Subset
from torch.cuda.amp import autocast, GradScaler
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
import argparse

# ==================== CONFIG ====================
class Config:
    INBREAST_IMG_DIR = "../data/JPG_INbreast_Adjusted"
    INBREAST_SPLIT_DIR = "../data/Split_5fold"
    SSL_CHECKPOINT_DIR = "../checkpoints"
    RESULTS_DIR = "../results_5fold_parallel"
    
    # MAXIMUM QUALITY SETTINGS
    BATCH_SIZE = 32  # Increased from 16 (2x speedup)
    EPOCHS = 50      # Full training
    BASE_LR = 1e-3
    MIN_LR = 1e-5
    WEIGHT_DECAY = 1e-4
    LABEL_SMOOTHING = 0.1
    
    # Mammography-specific normalization (computed from INBreast)
    MAMMO_MEAN = [0.1778, 0.1778, 0.1778]
    MAMMO_STD = [0.2638, 0.2638, 0.2638]
    
    NUM_CLASSES = 4
    LABEL_FRACTIONS = [0.25, 0.50, 1.0]
    PRETRAINING_METHODS = ['scratch', 'imagenet', 'mae', 'moco']
    NUM_FOLDS = 5
    
    # Train/Val split
    TRAIN_VAL_SPLIT = 0.8
    PATIENCE = 10  # More patience for best results
    
    # Mixed precision for speed
    USE_AMP = True
    
    # Will be set by command line args
    DEVICE = None
    NUM_WORKERS = 4  # Optimized for balance

os.makedirs(Config.RESULTS_DIR, exist_ok=True)

# ==================== TRANSFORMS ====================
def get_train_transforms():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((448, 448), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(5),
        transforms.RandomApply([transforms.ColorJitter(brightness=0.10, contrast=0.10)], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=Config.MAMMO_MEAN, std=Config.MAMMO_STD)
    ])

def get_test_transforms():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((448, 448), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=Config.MAMMO_MEAN, std=Config.MAMMO_STD)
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
    labels = [dataset[i][1] for i in range(len(dataset))]
    indices = list(range(len(dataset)))
    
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

# ==================== TRAINING (WITH MIXED PRECISION) ====================
def train_epoch(model, loader, criterion, optimizer, use_amp=True):
    model.train()
    total_loss = 0.0
    scaler = GradScaler() if use_amp else None
    
    for images, labels in loader:
        images = images.to(Config.DEVICE, non_blocking=True)
        labels = labels.to(Config.DEVICE, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)
        
        if use_amp:
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)

@torch.no_grad()
def evaluate(model, loader, compute_metrics=False):
    """Evaluate model on a dataset"""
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
    
    precision_per_class, recall_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
        all_labels, all_preds, average=None, zero_division=0
    )
    
    # ROC-AUC
    try:
        y_bin = label_binarize(all_labels, classes=range(Config.NUM_CLASSES))
        roc_auc_per_class = []
        for i in range(Config.NUM_CLASSES):
            if len(np.unique(all_labels)) > 1 and i in all_labels:
                roc_auc_per_class.append(roc_auc_score(y_bin[:, i], all_probs[:, i]))
            else:
                roc_auc_per_class.append(np.nan)
        
        valid_aucs = [x for x in roc_auc_per_class if not np.isnan(x)]
        roc_auc_macro = np.mean(valid_aucs) if valid_aucs else 0.0
        
        weights = support_per_class / np.sum(support_per_class)
        roc_auc_weighted = np.sum([auc * w for auc, w in zip(roc_auc_per_class, weights) 
                                    if not np.isnan(auc)])
        
    except Exception as e:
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
    """Train with validation monitoring - evaluate test ONLY at the end"""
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
        train_loss = train_epoch(model, train_loader, criterion, optimizer, use_amp=Config.USE_AMP)
        
        # Validation ONLY
        val_acc, val_loss, _, _ = evaluate(model, val_loader, compute_metrics=False)
        
        scheduler.step()
        
        # Track history
        training_history['train_loss'].append(train_loss)
        training_history['val_loss'].append(val_loss)
        training_history['val_acc'].append(val_acc)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= Config.PATIENCE:
            print(f"      Early stop @ epoch {epoch+1} (best: {best_epoch+1})")
            break
    
    # Load best model and evaluate on test ONCE
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    test_metrics = evaluate(model, test_loader, compute_metrics=True)
    
    return test_metrics, best_val_acc, training_history

# ==================== EXPERIMENT ====================
def run_experiment(pretraining, label_fraction, fold):
    """Run single experiment"""
    train_csv = os.path.join(Config.INBREAST_SPLIT_DIR, f'train_data_split{fold}.csv')
    test_csv = os.path.join(Config.INBREAST_SPLIT_DIR, f'test_data_split{fold}.csv')
    
    if not (os.path.exists(train_csv) and os.path.exists(test_csv)):
        print(f"      ⚠ Missing CSV for fold {fold}")
        return None
    
    # Create datasets
    full_train_dataset = MammogramDataset(
        train_csv, Config.INBREAST_IMG_DIR, 
        transform=get_train_transforms(), label_fraction=label_fraction
    )
    
    train_indices, val_indices = create_train_val_split(
        full_train_dataset, train_ratio=Config.TRAIN_VAL_SPLIT, random_seed=42
    )
    
    train_dataset = Subset(full_train_dataset, train_indices)
    
    val_base_dataset = MammogramDataset(
        train_csv, Config.INBREAST_IMG_DIR,
        transform=get_test_transforms(), label_fraction=label_fraction
    )
    val_dataset = Subset(val_base_dataset, val_indices)
    
    test_dataset = MammogramDataset(
        test_csv, Config.INBREAST_IMG_DIR, transform=get_test_transforms()
    )
    
    # Create loaders
    train_loader = DataLoader(
        train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True,
        num_workers=Config.NUM_WORKERS, pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False,
        num_workers=Config.NUM_WORKERS, pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False,
        num_workers=Config.NUM_WORKERS, pin_memory=True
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
def run_experiments(methods_to_run, gpu_id):
    """Run experiments for specified methods on specified GPU"""
    all_results = []
    
    print(f"\n{'='*70}")
    print(f"GPU {gpu_id}: Running methods {methods_to_run}")
    print(f"{'='*70}")
    
    for pretraining in methods_to_run:
        for label_frac in Config.LABEL_FRACTIONS:
            print(f"\n{pretraining.upper()} | {int(label_frac*100)}% labels")
            
            for fold in range(Config.NUM_FOLDS):
                print(f"  Fold {fold} ", end="", flush=True)
                
                start_time = time.time()
                result = run_experiment(pretraining, label_frac, fold)
                elapsed = time.time() - start_time
                
                if result:
                    all_results.append(result)
                    print(f"→ {elapsed/60:.1f}min | Val: {result['val_accuracy']:.3f} | " +
                          f"Test: {result['test_accuracy']:.3f} | F1: {result['test_f1_macro']:.3f}")
    
    # Save results with unique GPU file ID
    # Use env variable if set, otherwise use gpu_id
    file_id = int(os.environ.get('GPU_FILE_ID', gpu_id))
    output_file = os.path.join(Config.RESULTS_DIR, f'results_gpu{file_id}.json')
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✓ GPU {file_id} complete! Saved to {output_file}")
    return all_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='5-Fold CV on INBreast - Parallelized')
    parser.add_argument('--gpu', type=int, required=True, help='GPU ID to use')
    parser.add_argument('--methods', nargs='+', required=True, 
                       choices=['scratch', 'imagenet', 'mae', 'moco'],
                       help='Methods to run on this GPU')
    parser.add_argument('--fractions', nargs='+', type=float, default=[0.25, 0.50, 1.0],
                       help='Label fractions to run (default: all)')
    
    args = parser.parse_args()
    
    # Set device
    Config.DEVICE = torch.device(f'cuda:{args.gpu}')
    
    # Filter label fractions if specified
    Config.LABEL_FRACTIONS = args.fractions
    
    print(f"Starting on GPU {args.gpu}")
    print(f"Methods: {args.methods}")
    print(f"Label fractions: {args.fractions}")
    print(f"Batch size: {Config.BATCH_SIZE}")
    print(f"Epochs: {Config.EPOCHS}")
    print(f"Patience: {Config.PATIENCE}")
    print(f"Mixed precision: {Config.USE_AMP}")
    
    run_experiments(args.methods, args.gpu)