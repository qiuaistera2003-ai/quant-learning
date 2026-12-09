#!/bin/bash
# =====================================================
# 一键复现全部实验：bash 一键运行.sh
# 想重新下载最新数据：bash 一键运行.sh download
# =====================================================
set -e                                  # 任何一步出错就停下
cd "$(dirname "$0")"                    # 切换到本脚本所在文件夹

# 1. 第一次运行时自动建虚拟环境并装包（需要 Python 3.10 及以上）
if [ ! -d .venv ]; then
    PY=$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3)
    echo ">>> 用 $PY 创建虚拟环境 .venv 并安装依赖（只需一次，约几分钟）"
    "$PY" -m venv .venv
    .venv/bin/pip install --upgrade pip -q
    .venv/bin/pip install -r requirements.txt -q
fi
PY=.venv/bin/python

# 2. 数据：已有 data/csi300.csv 就直接用（保证结果可复现）；加参数 download 才重新下载
if [ ! -f data/csi300.csv ] || [ "$1" == "download" ]; then
    echo ">>> 第 1 步：下载数据"; $PY 01_下载数据.py
else
    echo ">>> 第 1 步：已有 data/csi300.csv，跳过下载"
fi

echo ">>> 第 2 步：计算波动率、小波去噪";  $PY 02_波动率与小波去噪.py
echo ">>> 第 3 步：训练模型、评估（约 3 分钟）"; $PY 03_训练与评估.py
echo ">>> 第 4 步：前视偏差剖析（约 3 分钟）";   $PY 04_前视偏差剖析.py
echo ">>> 第 5 步：画图";                       $PY 05_画图.py
echo ">>> 全部完成！表格在 results/，图在 figures/"
