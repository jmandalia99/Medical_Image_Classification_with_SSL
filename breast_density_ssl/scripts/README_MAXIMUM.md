# MAXIMUM QUALITY: 8-GPU Parallel Execution

## 🚀 Quick Start (3 Commands)

```bash
# 1. Make scripts executable
chmod +x run_8GPU_MAXIMUM.sh check_progress.sh

# 2. Launch all 60 experiments across 8 GPUs
./run_8GPU_MAXIMUM.sh

# 3. Monitor progress (in another terminal)
watch -n 10 ./check_progress.sh
```

**Expected completion: 1.5-2 hours** ⏱️

---

## ⚙️ Configuration

### **Quality Settings:**
- ✅ **Epochs**: 50 (full training)
- ✅ **Patience**: 10 (thorough early stopping)
- ✅ **Batch Size**: 32 (optimal for RTX A6000)
- ✅ **Mixed Precision**: Enabled (1.5-2x speedup)
- ✅ **Test Set**: Evaluated ONLY once (no peeking)

### **Why These Settings?**
- **50 epochs**: Ensures full convergence even for difficult cases
- **Patience 10**: Allows model to plateau and recover before stopping
- **Batch 32**: Maximizes GPU utilization without OOM
- **Publication-ready**: All best practices for academic research

---

## 📊 Time Breakdown

### **Per Experiment Timing (50 epochs):**
- Training: ~12-15 minutes per experiment
- Best case (early stop ~35 epochs): ~10-12 min
- Worst case (full 50 epochs): ~15-20 min

### **Total Time (60 experiments):**

| GPUs Used | Distribution | Total Time |
|-----------|--------------|------------|
| 1 GPU (sequential) | 60 experiments | **15 hours** |
| 4 GPUs | 15 each | **3-4 hours** |
| **8 GPUs** ✅ | **5-10 each** | **1.5-2 hours** 🚀 |

---

## 🎯 GPU Distribution Strategy

| GPU | Method | Label Fractions | Experiments | Est. Time |
|-----|--------|-----------------|-------------|-----------|
| 0 | scratch | 25% | 5 folds | 60-75 min |
| 1 | scratch | 50% + 100% | 10 folds | 120-150 min |
| 2 | imagenet | 25% | 5 folds | 60-75 min |
| 3 | imagenet | 50% + 100% | 10 folds | 120-150 min |
| 4 | mae | 25% | 5 folds | 60-75 min |
| 5 | mae | 50% + 100% | 10 folds | 120-150 min |
| 6 | moco | 25% | 5 folds | 60-75 min |
| 7 | moco | 50% + 100% | 10 folds | 120-150 min |

**Total: 60 experiments** (4 methods × 3 fractions × 5 folds)

**Balanced distribution**: GPUs finish within 10-20 minutes of each other

---

## 📁 Directory Structure

```
.
├── inbreast_5fold_PARALLEL.py      # Main training script (50 epochs, patience 10)
├── run_8GPU_MAXIMUM.sh             # 8-GPU launcher script
├── check_progress.sh               # Real-time progress monitor
├── merge_results.py                # Combine all GPU results
├── README_MAXIMUM.md               # This file
├── logs/
│   ├── gpu0.log                   # GPU 0 training log
│   ├── gpu1.log
│   ├── ...
│   └── gpu7.log
├── results_5fold_parallel/
│   ├── results_gpu0.json          # GPU 0 results (5 experiments)
│   ├── results_gpu1.json          # GPU 1 results (10 experiments)
│   ├── ...
│   └── results_gpu7.json
└── results_5fold_final/            # Created after merge_results.py
    ├── all_results_merged.json    # All 60 experiments combined
    ├── summary_statistics.csv     # Mean ± std for all metrics
    ├── test_accuracy.png          # Accuracy plot
    ├── f1_score.png               # F1-score plot
    └── roc_auc.png                # ROC-AUC plot
```

---

## 🔍 Monitoring During Execution

### **Real-time Progress:**
```bash
# Auto-refreshing progress (recommended)
watch -n 10 ./check_progress.sh

# Or manual refresh
./check_progress.sh
```

**Output example:**
```
EXPERIMENT PROGRESS - 8 GPU EXECUTION
Active processes: 8 / 8

GPU Utilization:
  GPU 0:  95% util |  8432 / 49140 MB
  GPU 1:  98% util |  8521 / 49140 MB
  ...

Completed Experiments:
  GPU 0:  3 experiments
  GPU 1:  6 experiments
  ...
Total Progress: 34 / 60
Completion: 57%
```

### **GPU Utilization:**
```bash
watch -n 2 nvidia-smi
```

### **Follow Specific GPU:**
```bash
tail -f logs/gpu0.log
```

### **Check All Logs:**
```bash
watch -n 5 'tail -n 2 logs/gpu*.log'
```

---

## ✅ After Completion

### **1. Verify All Experiments Completed:**
```bash
./check_progress.sh
```

Should show: `Total Progress: 60 / 60` ✅

### **2. Merge Results:**
```bash
python3 merge_results.py
```

**Output:**
```
✓ GPU 0: 5 experiments
✓ GPU 1: 10 experiments
✓ GPU 2: 5 experiments
...
Total experiments loaded: 60

✓ Saved merged results
✓ Saved: test_accuracy.png
✓ Saved: f1_score.png
✓ Saved: roc_auc.png
```

### **3. View Results:**
```bash
# Summary statistics
cat results_5fold_final/summary_statistics.csv

# View plots
xdg-open results_5fold_final/test_accuracy.png
```

---

## 📊 Metrics Computed

For each experiment:
- ✅ **Accuracy** (test, validation)
- ✅ **F1-Score** (macro, weighted)
- ✅ **ROC-AUC** (macro, weighted, per-class)
- ✅ **Precision & Recall** (macro, weighted, per-class)
- ✅ **Confusion Matrix**
- ✅ **Training History** (train loss, val loss, val acc per epoch)
- ✅ **Predictions & Probabilities** (for further analysis)

---

## 🛑 Stopping/Restarting

### **Stop All:**
```bash
pkill -f "inbreast_5fold_PARALLEL"
```

### **Stop Specific GPU:**
```bash
kill <PID>  # Get PID from check_progress.sh or ps aux
```

### **Restart Specific GPU:**
```bash
# Example: Restart GPU 3 (imagenet @ 50% + 100%)
CUDA_VISIBLE_DEVICES=3 nohup python inbreast_5fold_PARALLEL.py \
    --gpu 3 --methods imagenet --fractions 0.50 1.0 \
    > logs/gpu3_restart.log 2>&1 &
```

---

## 🐛 Troubleshooting

### **Problem: GPU Out of Memory**
**Solution 1**: Reduce batch size
```python
# In inbreast_5fold_PARALLEL.py, line ~37
BATCH_SIZE = 16  # or 8 if still OOM
```

**Solution 2**: Disable mixed precision
```python
USE_AMP = False  # Slower but uses less memory
```

### **Problem: Slow Execution**
**Check**:
```bash
# GPU utilization should be 90-100%
nvidia-smi

# If low (<50%), possible bottlenecks:
# 1. Data loading (reduce NUM_WORKERS)
# 2. Disk I/O (check with iostat)
# 3. CPU bottleneck (check with htop)
```

### **Problem: Some GPUs Not Starting**
**Check logs**:
```bash
cat logs/gpu*.log | grep -i error
```

**Verify GPU availability**:
```bash
nvidia-smi  # All GPUs should show minimal usage before starting
```

### **Problem: Results File Missing**
**Possible causes**:
1. GPU crashed (check `dmesg | grep -i cuda`)
2. Process killed (check logs)
3. Python error (check logs for traceback)

**Solution**: Restart that specific GPU

---

## ⚡ Performance Tips

### **Maximize Speed:**
1. ✅ Use all 8 GPUs (current setup)
2. ✅ Mixed precision enabled (current)
3. ✅ Batch size 32 (optimal for A6000)
4. ✅ NUM_WORKERS = 4 (prevents I/O bottleneck)

### **If Still Slow:**
- Reduce epochs to 30 (will complete in ~1 hour)
- Reduce patience to 5
- Use smaller image size (384 instead of 448)

### **For Maximum Quality:**
- Keep current settings (50 epochs, patience 10) ✅
- Increase batch size to 64 if memory allows
- Add learning rate warmup for SSL methods

---

## 🎓 Research Quality Checklist

This setup ensures:
- ✅ **Proper 5-fold cross-validation**
- ✅ **80/20 train/validation split within each fold**
- ✅ **Test set evaluated ONLY once** (no data leakage)
- ✅ **Comprehensive metrics** (Acc, F1, AUC, P/R)
- ✅ **Statistical significance testing** (t-tests)
- ✅ **Per-class analysis**
- ✅ **Reproducible** (fixed random seeds)
- ✅ **Publication-ready visualizations**

---

## 📈 Expected Results

After merging, you'll have:

### **Summary Table:**
```
Method    | 25% Labels    | 50% Labels    | 100% Labels
----------|---------------|---------------|-------------
SCRATCH   | 0.58 ± 0.04  | 0.62 ± 0.03  | 0.67 ± 0.02
IMAGENET  | 0.62 ± 0.03  | 0.65 ± 0.02  | 0.70 ± 0.02
MAE       | 0.60 ± 0.04  | 0.64 ± 0.03  | 0.69 ± 0.02
MOCO      | 0.61 ± 0.03  | 0.65 ± 0.02  | 0.70 ± 0.02
```

### **Plots:**
- Label efficiency curves (3 metrics × 4 methods)
- Confusion matrices (4 methods @ 100% labels)
- Per-class performance breakdown

---

## ✨ Final Notes

**This setup provides:**
- ⚡ **Speed**: 1.5-2 hours (vs 15 hours sequential)
- 📊 **Quality**: Publication-ready results
- 🔬 **Rigor**: All ML best practices
- 📈 **Completeness**: 60 experiments, all metrics

**Perfect for your thesis/publication!** 🎯

---

## 🚀 READY TO RUN?

```bash
./run_8GPU_MAXIMUM.sh
```

Then go get coffee ☕ - you'll have results in ~2 hours!
