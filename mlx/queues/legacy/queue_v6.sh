#!/bin/bash
# 队列 v6（launchd 托管版）：幂等——每阶段有 DONE 跳过、运行中防重入、崩溃由续训+launchd 兜底
cd "$(dirname "$0")/.."
ROOT=$(pwd)

stage () {  # kind tag steps save eval log
  local kind=$1 tag=$2 steps=$3 save=$4 eval_=$5 log_=$6
  if [ -f "$ROOT/runs/$tag/DONE" ]; then echo "[skip] $tag 已完成"; return; fi
  while pgrep -f -- "--tag $tag " > /dev/null; do echo "[wait] $tag 仍在运行"; sleep 300; done
  echo "[run ] $kind $tag  ($(date '+%F %T'))"
  cd "$ROOT/code"
  ../.venv/bin/python -u train.py --kind $kind --seed 0 --steps $steps --tag $tag \
      --save-every $save --eval-every $eval_ --log-every $log_
  cd "$ROOT"
}

stage D0  pilot_D0_s0  954 200 50 25
# R8 试点由用户于 2026-11-30 决定取消（旧家族结论由 R4 完成数据 + R8 死亡前读数定型）；
# 运行时目录中已放置 DONE 跳过标记，此行保留作历史记录。若将来要补 R8，删除 DONE 文件即可。
# stage R8  pilot_R8_s0  954 200 50 25
stage W2  pilot_W2_s0  954 200 50 25
stage W4  pilot_W4_s0  954 200 50 25
stage A   formal_A_s0  4200 300 100 50
stage A   formal_A_s1  4200 300 100 50
stage A   formal_A_s2  4200 300 100 50
echo "ALL STAGES DONE  ($(date '+%F %T'))"
