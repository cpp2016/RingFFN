#!/bin/bash
# 正式队列（方案甲前半）：等 R 组试点全部结束后 →
#   1) R16 第二种子试点  2) A 组 2.2B 正式 × 3 种子
# R4/R8 的 2.2B 正式在试点判读通过后另行开闸（见 docs/lab-notebook.zh.md 决策门）。
cd "$(dirname "$0")/.."
while pgrep -f "pilot_R.sh" > /dev/null || pgrep -f "train.py --kind" > /dev/null; do sleep 600; done

cd code
../.venv/bin/python -u train.py --kind R16 --seed 1 --steps 954 --tag pilot_R16_s1 --eval-every 50 --save-every 200 --log-every 25

../.venv/bin/python -u train.py --kind A --seed 0 --steps 4200 --tag formal_A_s0 --eval-every 100 --save-every 300 --log-every 50
../.venv/bin/python -u train.py --kind A --seed 1 --steps 4200 --tag formal_A_s1 --eval-every 100 --save-every 300 --log-every 50
../.venv/bin/python -u train.py --kind A --seed 2 --steps 4200 --tag formal_A_s2 --eval-every 100 --save-every 300 --log-every 50
echo "方案甲前半完成（R16 试点×2 + A 正式×3）"
