#!/bin/bash
# S4 试点（a=1/4，滑动版，带梯度检查点）。launchd 托管；崩溃后由断点续训接上。
cd "$(dirname "$0")"
RT=$(cd .. && pwd)
if [ -f "$RT/runs/pilot_S4_s0/DONE" ]; then echo "already done"; exit 0; fi
exec ../.venv/bin/python -u train.py --kind S4 --seed 0 --steps 954 --tag pilot_S4_s0 \
     --micro-seqs 32 --save-every 200 --eval-every 50 --log-every 25
