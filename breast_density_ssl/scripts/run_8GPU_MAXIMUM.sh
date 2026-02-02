#!/bin/bash
# run_8GPU_MAXIMUM.sh - Launch across ALL 8 GPUs for fastest execution
# 60 experiments distributed across 8 GPUs
# Expected time: 1.5-2 hours with 50 epochs, patience 10

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

echo "======================================================================="
echo "MAXIMUM QUALITY - 8 RTX A6000 GPUs"
echo "======================================================================="
echo "Settings: 50 epochs, patience 10, batch size 32, mixed precision"
echo "Total: 60 experiments (4 methods × 3 fractions × 5 folds)"
echo "Strategy: Distribute across 8 GPUs for maximum parallelization"
echo "Expected time: 1.5-2 hours"
echo ""

mkdir -p ../results_5fold_parallel
mkdir -p logs

# Clean up any existing processes
pkill -f "inbreast_5fold_PARALLEL.py" 2>/dev/null
sleep 2

# DISTRIBUTION STRATEGY FOR 8 GPUs:
# Split 60 experiments (4 methods × 3 fractions × 5 folds) across 8 GPUs
# Each GPU gets 7-8 experiments
#
# Distribution by (method, fraction) pairs:
# - scratch: 25%, 50%, 100% = 15 experiments total
# - imagenet: 25%, 50%, 100% = 15 experiments total  
# - mae: 25%, 50%, 100% = 15 experiments total
# - moco: 25%, 50%, 100% = 15 experiments total

echo "[GPU 0] scratch @ 25%"
CUDA_VISIBLE_DEVICES=0 nohup python inbreast_5fold_PARALLEL.py \
    --gpu 0 --methods scratch --fractions 0.25 \
    > logs/gpu0.log 2>&1 &
PID0=$!

echo "[GPU 1] scratch @ 50% + 100%"  
CUDA_VISIBLE_DEVICES=1 nohup python inbreast_5fold_PARALLEL.py \
    --gpu 1 --methods scratch --fractions 0.50 1.0 \
    > logs/gpu1.log 2>&1 &
PID1=$!

echo "[GPU 2] imagenet @ 25%"
CUDA_VISIBLE_DEVICES=2 nohup python inbreast_5fold_PARALLEL.py \
    --gpu 2 --methods imagenet --fractions 0.25 \
    > logs/gpu2.log 2>&1 &
PID2=$!

echo "[GPU 3] imagenet @ 50% + 100%"
CUDA_VISIBLE_DEVICES=3 nohup python inbreast_5fold_PARALLEL.py \
    --gpu 3 --methods imagenet --fractions 0.50 1.0 \
    > logs/gpu3.log 2>&1 &
PID3=$!

echo "[GPU 4] mae @ 25%"
CUDA_VISIBLE_DEVICES=4 nohup python inbreast_5fold_PARALLEL.py \
    --gpu 4 --methods mae --fractions 0.25 \
    > logs/gpu4.log 2>&1 &
PID4=$!

echo "[GPU 5] mae @ 50% + 100%"
CUDA_VISIBLE_DEVICES=5 nohup python inbreast_5fold_PARALLEL.py \
    --gpu 5 --methods mae --fractions 0.50 1.0 \
    > logs/gpu5.log 2>&1 &
PID5=$!

echo "[GPU 6] moco @ 25%"
CUDA_VISIBLE_DEVICES=6 nohup python inbreast_5fold_PARALLEL.py \
    --gpu 6 --methods moco --fractions 0.25 \
    > logs/gpu6.log 2>&1 &
PID6=$!

echo "[GPU 7] moco @ 50% + 100%"
CUDA_VISIBLE_DEVICES=7 nohup python inbreast_5fold_PARALLEL.py \
    --gpu 7 --methods moco --fractions 0.50 1.0 \
    > logs/gpu7.log 2>&1 &
PID7=$!

sleep 3

echo ""
echo "======================================================================="
echo "✓ ALL 8 GPUs LAUNCHED!"
echo "======================================================================="
echo "PIDs: $PID0 $PID1 $PID2 $PID3 $PID4 $PID5 $PID6 $PID7"
echo ""
echo "Distribution:"
echo "  GPUs 0,2,4,6: 25% labels (5 experiments each)"
echo "  GPUs 1,3,5,7: 50% + 100% labels (10 experiments each)"
echo "  Total: 60 experiments"
echo ""
echo "Expected completion: 1.5-2 hours"
echo ""
echo "======================================================================="
echo "MONITORING COMMANDS:"
echo "======================================================================="
echo "Progress summary:    ./check_progress.sh"
echo "GPU utilization:     watch -n 2 nvidia-smi"
echo "Live logs (GPU 0):   tail -f logs/gpu0.log"
echo "All logs:            watch -n 5 'tail -n 2 logs/gpu*.log'"
echo ""
echo "After completion:"
echo "  python3 merge_results.py"
echo ""
echo "======================================================================="
echo "Experiments running in background..."
echo "You can safely close this terminal (processes will continue)"
echo "======================================================================="