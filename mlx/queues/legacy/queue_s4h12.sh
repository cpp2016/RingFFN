#!/bin/bash
# 顺序队列：R4S（把 R4 做对：稠密注意力 + 真滑动环形 FFN）→ S4H12（等头数注意力 12×128）
# launchd 托管；崩溃后自动续训（train.py 从 resume.json 恢复）。

cd "$(dirname "$0")" || exit 1
RT=$(cd .. && pwd)
set -o pipefail

run_one() {
    kind=$1
    tag=$2
    n=0
    while [ ! -f "$RT/runs/$tag/DONE" ] && [ $n -lt 5 ]; do
        n=$((n + 1))
        echo "[queue] $tag 第 $n 次启动 $(date)"
        ../.venv/bin/python -u train.py --kind "$kind" --seed 0 --steps 954 --tag "$tag" \
            --micro-seqs 32 --save-every 200 --eval-every 50 --log-every 25 2>&1 | tee -a "$RT/${tag}.log"
        echo "[queue] $tag 退出码 $? $(date)"
        sleep 15
    done
}

run_one R4S pilot_R4S_s0
run_one S4H12 pilot_S4H12_s0
echo "[queue] 全部完成 $(date)"
