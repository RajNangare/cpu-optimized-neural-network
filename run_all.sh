#!/bin/bash

echo "=============================="
echo " CPU Parallel Neural Network "
echo "=============================="

echo ""
echo "[1] Compiling programs..."

g++ -O2 -std=c++17 nn_single.cpp -o nn_single
g++ -O2 -std=c++17 -fopenmp nn_parallel.cpp -o nn_parallel

if [ $? -ne 0 ]; then
    echo "Compilation failed."
    exit 1
fi

echo "Compilation successful."
echo ""

echo "[2] Running single-threaded neural network..."
time ./nn_single
echo ""

echo "[3] Running parallel neural network with different thread counts..."

for threads in 1 2 4 8
do
    echo "---------------------------------"
    echo "OMP_NUM_THREADS = $threads"
    export OMP_NUM_THREADS=$threads
    time ./nn_parallel
done

echo ""

echo "[4] Running perf analysis (if permitted)..."

if command -v perf &> /dev/null
then
    perf stat ./nn_single 2> perf_single.txt
    perf stat ./nn_parallel 2> perf_parallel.txt
    echo "Perf results saved to perf_single.txt and perf_parallel.txt"
else
    echo "perf tool not found. Skipping perf analysis."
fi

echo ""
echo "All experiments completed."
