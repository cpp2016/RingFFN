#!/bin/bash
# R 组 0.5B 试点队列：等当前 train.py 结束后依次跑 R4/R8/R16（各 1 种子）
cd "$(dirname "$0")/.."
while pgrep -f "train.py --kind" > /dev/null; do sleep 300; done
cd code
../.venv/bin/python -u train.py --kind R4  --seed 0 --steps 954 --tag pilot_R4_s0  --eval-every 50 --save-every 200 --log-every 25
../.venv/bin/python -u train.py --kind R8  --seed 0 --steps 954 --tag pilot_R8_s0  --eval-every 50 --save-every 200 --log-every 25
../.venv/bin/python -u train.py --kind R16 --seed 0 --steps 954 --tag pilot_R16_s0 --eval-every 50 --save-every 200 --log-every 25
echo "R 组试点全部完成"
