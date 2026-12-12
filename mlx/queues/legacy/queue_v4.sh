#!/bin/bash
# 队列 v4（2026-11-30）：R8 试点重跑（支持续训）→ D0/W2/W4 试点 → A 2.2B 正式 ×3
cd "$(dirname "$0")/.."
while pgrep -f "train.py --kind" > /dev/null; do sleep 600; done
cd code
../.venv/bin/python -u train.py --kind R8 --seed 0 --steps 954 --tag pilot_R8_s0 --eval-every 50 --save-every 200 --log-every 25
../.venv/bin/python -u train.py --kind D0 --seed 0 --steps 954 --tag pilot_D0_s0 --eval-every 50 --save-every 200 --log-every 25
../.venv/bin/python -u train.py --kind W2 --seed 0 --steps 954 --tag pilot_W2_s0 --eval-every 50 --save-every 200 --log-every 25
../.venv/bin/python -u train.py --kind W4 --seed 0 --steps 954 --tag pilot_W4_s0 --eval-every 50 --save-every 200 --log-every 25
../.venv/bin/python -u train.py --kind A --seed 0 --steps 4200 --tag formal_A_s0 --eval-every 100 --save-every 300 --log-every 50
../.venv/bin/python -u train.py --kind A --seed 1 --steps 4200 --tag formal_A_s1 --eval-every 100 --save-every 300 --log-every 50
../.venv/bin/python -u train.py --kind A --seed 2 --steps 4200 --tag formal_A_s2 --eval-every 100 --save-every 300 --log-every 50
echo "队列 v4 完成"
