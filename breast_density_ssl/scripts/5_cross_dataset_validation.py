"""
Phase 3: Cross-Dataset Validation
Train on one dataset, test on another
Proves generalization across vendors/sites
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import torchvision.models as models
import pandas as pd
from PIL import Image
import os
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import json
import time

# ==================== CONFIG ====================
class Config:
    INBREAST_IMG_DIR = "./data/JPG_INbreast_Adjusted"
    INBREAST_SPLIT_DIR = "./data/Split_5fold"
    CBIS_IMG_DIR = "./data/CBIS_Processed"
    CBIS_SPLIT_DIR = "./data/CBIS_Split_5fold"
    SSL_CHECKPOINT_DIR = "./checkpoints"
    RESULTS_DIR = "./results_cross_dataset"
    
    BATCH_SIZE = 16
    EPOCHS = 30
    LEARNING_RATE = 1e-4
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NUM_WORKERS = 8
    NUM_CLASSES = 4

os.makedirs(Config.RESULTS_DIR, exist_ok=True)

print("="*70)
print("CROSS-DATASET VALIDATION")
print("="*70)
print("Testing generalization across datasets")

# ==================== DATASET ====================
class MammogramDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.df = pd.read_csv(csv_file)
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

def load_full_dataset(dataset_name):
    """Load all folds combined for a dataset"""
    if dataset_name == 'inbreast':
        img_dir = Config.INBREAST_IMG_DIR
        split_dir = Config.INBREAST_SPLIT_DIR
    else:
        img_dir = Config.CBIS_IMG_DIR
        split_dir = Config.CBIS_SPLIT_DIR
    
    # Combine all training folds
    train_dfs = []
    test_dfs = []
    
    for fold in range(5):
        train_csv = os.path.join(split_dir, f'train_data_split{fold}.csv')
        test_csv = os.path.join(split_dir, f'test_data_split{fold}.csv')
        
        if os.path.exists(train_csv):
            train_dfs.append(pd.read_csv(train_csv))
        if os.path.exists(test_csv):
            test_dfs.append(pd.read_csv(test_csv))
    
    # Combine and remove duplicates
    train_df = pd.concat(train_dfs).drop_duplicates().reset_index(drop=True)
    test_df = pd.concat(test_dfs).drop_duplicates().reset_index(drop=True)
    
    return train_df, test_df, img_dir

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
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return accuracy_score(all_labels, all_preds), all_preds, all_labels

def train_and_evaluate(model, train_loader, test_loader, device, epochs):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    
    for epoch in range(epochs):
        train_epoch(model, train_loader, criterion, optimizer, device)
        
        if (epoch + 1) % 10 == 0:
            test_acc, _, _ = evaluate(model, test_loader, device)
            print(f"    Epoch {epoch+1}/{epochs}: Test Acc = {test_acc:.4f}")
    
    # Final evaluation
    test_acc, preds, labels = evaluate(model, test_loader, device)
    return test_acc, preds, labels

# ==================== CROSS-DATASET EXPERIMENT ====================
def run_cross_dataset_experiment(train_dataset, test_dataset, pretraining):
    """
    Train on one dataset, test on another
    """
    print(f"\n  Method: {pretraining.upper()}")
    
    # Data transforms
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_df, _, train_img_dir = load_full_dataset(train_dataset)
    test_df, _, test_img_dir = load_full_dataset(test_dataset)
    
    # Save to temp CSV
    train_csv = '/tmp/train_cross.csv'
    test_csv = '/tmp/test_cross.csv'
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)
    
    train_data = MammogramDataset(train_csv, train_img_dir, train_transform)
    test_data = MammogramDataset(test_csv, test_img_dir, test_transform)
    
    print(f"    Train: {len(train_data)} samples | Test: {len(test_data)} samples")
    
    train_loader = DataLoader(train_data, batch_size=Config.BATCH_SIZE, shuffle=True,
                              num_workers=Config.NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_data, batch_size=Config.BATCH_SIZE, shuffle=False,
                             num_workers=Config.NUM_WORKERS, pin_memory=True)
    
    # Create and train model
    model = create_model(pretraining).to(Config.DEVICE)
    
    print(f"    Training...")
    acc, preds, labels = train_and_evaluate(model, train_loader, test_loader, 
                                            Config.DEVICE, Config.EPOCHS)
    
    print(f"    Final Accuracy: {acc:.4f}")
    
    return {
        'train_dataset': train_dataset,
        'test_dataset': test_dataset,
        'pretraining': pretraining,
        'accuracy': float(acc),
        'predictions': [int(x) for x in preds],
        'labels': [int(x) for x in labels]
    }

# ==================== MAIN ====================
def run_all_cross_experiments():
    """
    4 experiments:
    1. Train INBreast → Test CBIS (ImageNet)
    2. Train INBreast → Test CBIS (MAE)
    3. Train CBIS → Test INBreast (ImageNet)
    4. Train CBIS → Test INBreast (MAE)
    """
    
    all_results = []
    experiments = [
        ('inbreast', 'cbis', 'imagenet'),
        ('inbreast', 'cbis', 'mae'),
        ('cbis', 'inbreast', 'imagenet'),
        ('cbis', 'inbreast', 'mae'),
    ]
    
    for i, (train_ds, test_ds, method) in enumerate(experiments):
        print(f"\n{'='*70}")
        print(f"EXPERIMENT {i+1}/4: Train on {train_ds.upper()} → Test on {test_ds.upper()}")
        print(f"{'='*70}")
        
        result = run_cross_dataset_experiment(train_ds, test_ds, method)
        all_results.append(result)
        
        # Save individual result
        filename = f'cross_{train_ds}_to_{test_ds}_{method}.json'
        with open(os.path.join(Config.RESULTS_DIR, filename), 'w') as f:
            json.dump(result, f, indent=2)
    
    # Save all results
    with open(os.path.join(Config.RESULTS_DIR, 'all_cross_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    
    return all_results

# ==================== VISUALIZATION ====================
def plot_cross_results(results):
    """Create cross-dataset comparison plots"""
    
    # Summary table
    summary_data = []
    for r in results:
        summary_data.append({
            'Train': r['train_dataset'].upper(),
            'Test': r['test_dataset'].upper(),
            'Method': r['pretraining'].upper(),
            'Accuracy': r['accuracy']
        })
    
    df = pd.DataFrame(summary_data)
    
    print("\n" + "="*70)
    print("CROSS-DATASET RESULTS")
    print("="*70)
    print(df.to_string(index=False))
    
    df.to_csv(os.path.join(Config.RESULTS_DIR, 'cross_summary.csv'), index=False)
    
    # Bar plot
    plt.figure(figsize=(12, 6))
    
    x = np.arange(len(df))
    bars = plt.bar(x, df['Accuracy'], color=['blue' if 'IMAGENET' in m else 'green' 
                                             for m in df['Method']])
    
    plt.xlabel('Experiment', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Cross-Dataset Generalization', fontsize=14, fontweight='bold')
    plt.xticks(x, [f"{r['Train']}→{r['Test']}\n({r['Method']})" for _, r in df.iterrows()], 
              rotation=45, ha='right')
    plt.ylim([0, 1])
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(Config.RESULTS_DIR, 'cross_dataset_comparison.png'), dpi=300)
    print("\n  ✓ Saved: cross_dataset_comparison.png")
    plt.close()
    
    # Domain shift analysis
    print("\n" + "="*70)
    print("DOMAIN SHIFT ANALYSIS")
    print("="*70)
    
    for train_ds in ['inbreast', 'cbis']:
        for test_ds in ['inbreast', 'cbis']:
            if train_ds == test_ds:
                continue
            
            imagenet_result = [r for r in results if r['train_dataset'] == train_ds and 
                              r['test_dataset'] == test_ds and r['pretraining'] == 'imagenet']
            mae_result = [r for r in results if r['train_dataset'] == train_ds and 
                         r['test_dataset'] == test_ds and r['pretraining'] == 'mae']
            
            if imagenet_result and mae_result:
                imagenet_acc = imagenet_result[0]['accuracy']
                mae_acc = mae_result[0]['accuracy']
                improvement = (mae_acc - imagenet_acc) * 100
                
                print(f"\nTrain {train_ds.upper()} → Test {test_ds.upper()}:")
                print(f"  ImageNet: {imagenet_acc:.4f}")
                print(f"  MAE:      {mae_acc:.4f}")
                print(f"  SSL Improvement: {improvement:+.2f} percentage points")

# ==================== RUN ====================
if __name__ == "__main__":
    start = time.time()
    
    print("\nStarting cross-dataset validation...")
    print("This tests if SSL generalizes better across datasets\n")
    
    results = run_all_cross_experiments()
    
    print("\n" + "="*70)
    print("CREATING PLOTS")
    print("="*70)
    plot_cross_results(results)
    
    total_time = time.time() - start
    print("\n" + "="*70)
    print("CROSS-DATASET VALIDATION COMPLETE!")
    print("="*70)
    print(f"Time: {total_time/3600:.2f} hours")
    print(f"Results: {Config.RESULTS_DIR}/")