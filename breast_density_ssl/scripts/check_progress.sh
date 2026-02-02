#!/bin/bash
# check_progress.sh - Monitor parallel experiment progress

clear
echo "======================================================================="
echo "EXPERIMENT PROGRESS - 8 GPU EXECUTION"
echo "======================================================================="
date
echo ""

# Check if processes are running
RUNNING=$(ps aux | grep -c "[i]nbreast_5fold_PARALLEL.py")
echo "Active processes: $RUNNING / 8"
echo ""

# Check GPU utilization
echo "GPU Utilization:"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | \
    awk -F', ' '{printf "  GPU %s: %3s%% util | %5s / %5s MB\n", $1, $2, $3, $4}'
echo ""

# Count completed experiments from all result files
if [ -d "results_5fold_parallel" ]; then
    echo "Completed Experiments:"
    TOTAL_COMPLETED=0
    for i in {0..7}; do
        file="results_5fold_parallel/results_gpu$i.json"
        if [ -f "$file" ]; then
            COUNT=$(python3 -c "import json; print(len(json.load(open('$file'))))" 2>/dev/null || echo "0")
            TOTAL_COMPLETED=$((TOTAL_COMPLETED + COUNT))
            printf "  GPU %d: %2d experiments\n" $i $COUNT
        else
            printf "  GPU %d:  0 experiments (not started)\n" $i
        fi
    done
    echo ""
    echo "Total Progress: $TOTAL_COMPLETED / 60"
    
    if [ $TOTAL_COMPLETED -gt 0 ]; then
        PERCENT=$((TOTAL_COMPLETED * 100 / 60))
        echo "Completion: $PERCENT%"
        
        # Estimate time remaining
        if [ $TOTAL_COMPLETED -lt 60 ]; then
            echo ""
            echo "Status: Running... ⏳"
        else
            echo ""
            echo "Status: COMPLETE! ✅"
            echo ""
            echo "Next step: python3 merge_results.py"
        fi
    fi
else
    echo "No results directory found yet"
fi

echo ""
echo "======================================================================="
echo "Latest Activity (last 2 lines per GPU):"
echo "======================================================================="
for i in {0..7}; do
    if [ -f "logs/gpu$i.log" ]; then
        echo "--- GPU $i ---"
        tail -n 2 "logs/gpu$i.log" 2>/dev/null || echo "  (empty log)"
    fi
done

echo ""
echo "======================================================================="
echo "Commands:"
echo "  Monitor continuously: watch -n 5 ./check_progress.sh"
echo "  View specific log:    tail -f logs/gpu0.log"
echo "  GPU details:          nvidia-smi"
echo "======================================================================="
