#!/bin/bash
# launch_8gpu_corrected.sh - Proper GPU mapping for separate result files

cd ~/Mammography/breast_density_ssl/scripts

echo "Killing old processes..."
pkill -f "inbreast_5fold_PARALLEL"
sleep 2

echo "Launching 8 GPUs with proper file mapping..."

# Each gets a unique results filename via environment variable
CUDA_VISIBLE_DEVICES=0 GPU_FILE_ID=0 python inbreast_5fold_PARALLEL.py --gpu 0 --methods scratch --fractions 0.25 > logs/gpu0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 GPU_FILE_ID=1 python inbreast_5fold_PARALLEL.py --gpu 0 --methods scratch --fractions 0.50 1.0 > logs/gpu1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 GPU_FILE_ID=2 python inbreast_5fold_PARALLEL.py --gpu 0 --methods imagenet --fractions 0.25 > logs/gpu2.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 GPU_FILE_ID=3 python inbreast_5fold_PARALLEL.py --gpu 0 --methods imagenet --fractions 0.50 1.0 > logs/gpu3.log 2>&1 &
CUDA_VISIBLE_DEVICES=4 GPU_FILE_ID=4 python inbreast_5fold_PARALLEL.py --gpu 0 --methods mae --fractions 0.25 > logs/gpu4.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 GPU_FILE_ID=5 python inbreast_5fold_PARALLEL.py --gpu 0 --methods mae --fractions 0.50 1.0 > logs/gpu5.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 GPU_FILE_ID=6 python inbreast_5fold_PARALLEL.py --gpu 0 --methods moco --fractions 0.25 > logs/gpu6.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 GPU_FILE_ID=7 python inbreast_5fold_PARALLEL.py --gpu 0 --methods moco --fractions 0.50 1.0 > logs/gpu7.log 2>&1 &

sleep 2
echo ""
echo "All 8 GPUs launched!"
echo "Monitor: watch -n 10 'bash check_progress.sh'"