#!/bin/bash
# 数据流水线：逐片 下载(curl 断点续传) → 分词(追加 memmap) → 删分片
# 目标 2.3B tokens；tokenize_parquet.py 自带配额控制与续传。
set -u
cd "$(dirname "$0")/.."
export HF_ENDPOINT=https://hf-mirror.com

# 分片清单：每行一个 parquet 文件名，例如 "data/CC-MAIN-2021-10/..."。
# 原始清单未保存，需要按 RefinedWeb 仓库的目录结构重新生成（见报告 §13.3）。
SHARDS=${SHARDS:-/tmp/rw_first.txt}
i=0
for p in $(cat "$SHARDS" | head -25); do
  i=$((i+1))
  raw="data/raw/s$(printf %02d $i).parquet"
  # 已下载完整则跳过（大小>0 且 tokenize 已处理过的不易判断，靠目标配额兜底）
  if [ ! -s "$raw" ]; then
    echo "[dl $i] $p"
    curl -sL -C - --retry 5 --retry-delay 3 -o "$raw" "https://hf-mirror.com/datasets/tiiuae/falcon-refinedweb/resolve/main/$p" || { echo "[dl $i] 失败重试"; sleep 5; curl -sL -C - -o "$raw" "https://hf-mirror.com/datasets/tiiuae/falcon-refinedweb/resolve/main/$p"; }
  fi
  [ -s "$raw" ] || { echo "[dl $i] 放弃该分片"; continue; }
  echo "[tok $i] 分词 $raw"
  .venv/bin/python -u mlx/tokenize_parquet.py "$raw"
  rm -f "$raw"
  n=$(stat -f%z data/train.bin 2>/dev/null || echo 0)
  v=$(stat -f%z data/val.bin 2>/dev/null || echo 0)
  total=$(( (n + v) / 2 ))
  echo "[进度] $((total/1000000))M / 2300M tokens"
  if [ "$total" -ge 2300000000 ]; then echo "数据达标，停止"; break; fi
done
echo "DATA PIPELINE DONE"
