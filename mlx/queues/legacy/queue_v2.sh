#!/bin/bash
# 队列 v2（2026-11-30，用户决策：R16 缓一缓，插入投影层稀疏阶梯）：
#   等 R8 试点结束 → Q4 试点（FFN 稠密 + QKVO 环形）→ R4Q4 试点（两者皆环形）
#   → A 2.2B 正式 ×3 种子
# R16 试点与 R4/R8 的 2.2B 正式待判读后手动开闸。
cd "$(dirname "$0")/.."
while pgrep -f "train.py --kind" > /dev/null; do sleep 600; done

cd code
../.venv/bin/python -u train.py --kind Q4   --seed 0 --steps 954 --tag pilot_Q4_s0   --eval-every 50 --save-every 200 --log-every 25
../.venv/bin/python -u train.py --kind R4Q4 --seed 0 --steps 954 --tag pilot_R4Q4_s0 --eval-every 50 --save-every 200 --log-every 25

../.venv/bin/python -u train.py --kind A --seed 0 --steps 4200 --tag formal_A_s0 --eval-every 100 --save-every 300 --log-every 50
../.venv/bin/python -u train.py --kind A --seed 1 --steps 4200 --tag formal_A_s1 --eval-every 100 --save-every 300 --log-every 50
../.venv/bin/python -u train.py --kind A --seed 2 --steps 4200 --tag formal_A_s2 --eval-every 100 --save-every 300 --log-every 50
echo "队列 v2 完成（Q4/R4Q4 试点 + A 正式×3）"
