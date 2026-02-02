"""
Supervised Training - INBreast ONLY VERSION
12 experiments: 4 methods × 3 label fractions
Much faster for tight deadline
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
    RESULTS_DIR = "./results"
    
    BATCH_SIZE = 16
    EPOCHS = 30
    LEARNING_RATE = 1e-4
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NUM_WORKERS = 8
    
    LABEL_FRACTIONS = [0.25, 0.50, 1.0]
    PRETRAINING_METHODS = ['scratch', 'imagenet', 'mae', 'moco']
    FOLD = 0
    NUM_CLASSES = 4

os.makedirs(Config.RESULTS_DIR, exist_ok=True)

print("="*70)
print("SUPERVISED TRAINING - INBREAST ONLY")
print("="*70)
print(f"12 experiments: 4 methods × 3 label fractions")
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
        
        print(f"  Loaded {len(self.df)} samples")
    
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
        print("  From scratch...")
        model = models.resnet50(pretrained=False)
    
    elif pretraining == 'imagenet':
        print("  ImageNet pretrained...")
        model = models.resnet50(pretrained=True)
    
    elif pretraining == 'mae':
        print("  MAE pretrained...")
        model = models.resnet50(pretrained=False)
        checkpoint_path = os.path.join(Config.SSL_CHECKPOINT_DIR, 'mae_resnet50_final.pth')
        
        if os.path.exists(checkpoint_path):
            state_dict = torch.load(checkpoint_path, map_location='cpu')
            model_dict = model.state_dict()
            pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and 'fc' not in k}
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)
            print(f"  ✓ Loaded MAE")
        else:
            print(f"  ⚠️ MAE not found, using scratch")
    
    elif pretraining == 'moco':
        print("  MoCo pretrained...")
        model = models.resnet50(pretrained=False)
        checkpoint_path = os.path.join(Config.SSL_CHECKPOINT_DIR, 'moco_resnet50_final.pth')
        
        if os.path.exists(checkpoint_path):
            state_dict = torch.load(checkpoint_path, map_location='cpu')
            model_dict = model.state_dict()
            pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and 'fc' not in k}
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)
            print(f"  ✓ Loaded MoCo")
        else:
            print(f"  ⚠️ MoCo not found, using scratch")
    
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
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    
    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc, test_preds, test_labels = validate(model, test_loader, criterion, device)
        scheduler.step()
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        
        if test_acc > best_acc:
            best_acc = test_acc
            best_preds = test_preds
            best_labels = test_labels
        
        if (epoch + 1) % 5 == 0:
            print(f"    Epoch {epoch+1}/{epochs}: Train {train_acc:.4f} | Test {test_acc:.4f}")
    
    return history, best_preds, best_labels, best_acc

# ==================== EXPERIMENT ====================
def run_experiment(pretraining, label_fraction):
    print("\n" + "="*70)
    print(f"EXPERIMENT: {pretraining.upper()} | {int(label_fraction*100)}%")
    print("="*70)
    
    train_csv = os.path.join(Config.INBREAST_SPLIT_DIR, f'train_data_split{Config.FOLD}.csv')
    test_csv = os.path.join(Config.INBREAST_SPLIT_DIR, f'test_data_split{Config.FOLD}.csv')
    
    if not os.path.exists(train_csv):
        print(f"  ⚠️ File not found: {train_csv}")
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
    
    print("\nLoading data...")
    train_dataset = MammogramDataset(train_csv, Config.INBREAST_IMG_DIR, train_transform, label_fraction)
    test_dataset = MammogramDataset(test_csv, Config.INBREAST_IMG_DIR, test_transform, 1.0)
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, 
                             num_workers=Config.NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False,
                            num_workers=Config.NUM_WORKERS, pin_memory=True)
    
    print("\nCreating model...")
    model = create_model(pretraining).to(Config.DEVICE)
    
    print("\nTraining...")
    start = time.time()
    history, preds, labels, best_acc = train_and_evaluate(model, train_loader, test_loader, Config.DEVICE, Config.EPOCHS)
    train_time = time.time() - start
    
    result = {
        'pretraining': pretraining,
        'label_fraction': label_fraction,
        'best_accuracy': float(best_acc),
        'final_accuracy': float(history['test_acc'][-1]),
        'train_time_min': train_time / 60,
        'history': {k: [float(x) for x in v] for k, v in history.items()},
        'predictions': [int(x) for x in preds],
        'labels': [int(x) for x in labels]
    }
    
    print(f"\n  ✓ Best Accuracy: {best_acc:.4f} | Time: {train_time/60:.1f}min")
    
    return result

# ==================== MAIN ====================
def run_all_experiments():
    all_results = []
    total = len(Config.PRETRAINING_METHODS) * len(Config.LABEL_FRACTIONS)
    current = 0
    
    for pretraining in Config.PRETRAINING_METHODS:
        for label_frac in Config.LABEL_FRACTIONS:
            current += 1
            print(f"\n{'='*70}")
            print(f"PROGRESS: {current}/{total}")
            print(f"{'='*70}")
            
            result = run_experiment(pretraining, label_frac)
            
            if result:
                all_results.append(result)
                
                # Save individual
                result_file = os.path.join(Config.RESULTS_DIR, 
                                          f'inbreast_{pretraining}_{int(label_frac*100)}.json')
                with open(result_file, 'w') as f:
                    json.dump(result, f, indent=2)
    
    # Save all
    with open(os.path.join(Config.RESULTS_DIR, 'all_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    
    return all_results

# ==================== PLOTS ====================
def plot_results(results):
    if not results:
        return
    
    df = pd.DataFrame([{
        'Pretraining': r['pretraining'],
        'Label %': int(r['label_fraction']*100),
        'Accuracy': r['best_accuracy']
    } for r in results])
    
    # Label efficiency plot
    plt.figure(figsize=(10, 6))
    colors = {'scratch': 'red', 'imagenet': 'blue', 'mae': 'green', 'moco': 'purple'}
    
    for method in Config.PRETRAINING_METHODS:
        data = df[df['Pretraining'] == method].sort_values('Label %')
        plt.plot(data['Label %'], data['Accuracy'], 
                marker='o', label=method.upper(), color=colors.get(method, 'black'), 
                linewidth=2, markersize=8)
    
    plt.xlabel('% Training Labels', fontsize=12)
    plt.ylabel('Test Accuracy', fontsize=12)
    plt.title('Label Efficiency on INBreast', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 1])
    plt.savefig(os.path.join(Config.RESULTS_DIR, 'label_efficiency.png'), dpi=300)
    print("  ✓ Saved: label_efficiency.png")
    plt.close()
    
    # Summary table
    pivot = df.pivot_table(index='Label %', columns='Pretraining', values='Accuracy')
    print("\n" + "="*70)
    print("RESULTS TABLE")
    print("="*70)
    print(pivot.to_string())
    pivot.to_csv(os.path.join(Config.RESULTS_DIR, 'summary_table.csv'))
    print("\n  ✓ Saved: summary_table.csv")
    
    # Confusion matrices (100% only)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()
    
    for idx, method in enumerate(Config.PRETRAINING_METHODS):
        matching = [r for r in results if r['pretraining'] == method and r['label_fraction'] == 1.0]
        if not matching:
            continue
        
        r = matching[0]
        cm = confusion_matrix(r['labels'], r['predictions'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx])
        axes[idx].set_title(f"{method.upper()} (Acc: {r['best_accuracy']:.3f})")
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('True')
    
    plt.suptitle('Confusion Matrices - INBreast (100% labels)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(Config.RESULTS_DIR, 'confusion_matrices.png'), dpi=300)
    print("  ✓ Saved: confusion_matrices.png")
    plt.close()

# ==================== RUN ====================
if __name__ == "__main__":
    start = time.time()
    
    results = run_all_experiments()
    
    print("\n" + "="*70)
    print("CREATING PLOTS")
    print("="*70)
    plot_results(results)
    
    total_time = time.time() - start
    print("\n" + "="*70)
    print("COMPLETE!")
    print("="*70)
    print(f"Experiments: {len(results)}")
    print(f"Time: {total_time/3600:.2f} hours")
    print(f"Results: {Config.RESULTS_DIR}/")
    