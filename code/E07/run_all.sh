#!/bin/zsh
# E07: run K1, K2, K3 in sequence, logging German local time before and after each (logs/times.log).
cd "${0:A:h}"
stamp() { echo "$1 $(date '+%Y-%m-%d %H:%M:%S')" >> logs/times.log; }
stamp "K1_start"; python3 run_k1.py 8 > logs/k1.log 2>&1; stamp "K1_end"
stamp "K2_start"; python3 run_k2.py 8 > logs/k2.log 2>&1; stamp "K2_end"
stamp "K3_start"; python3 run_k3.py > logs/k3.log 2>&1; stamp "K3_end"
