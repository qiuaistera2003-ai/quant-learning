# -*- coding: utf-8 -*-
"""
全局参数都放在这里，想改实验设置只改这个文件。
"""
import os

# ---------- 路径 ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULT_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")
RAW_CSV = os.path.join(DATA_DIR, "csi300.csv")          # 原始日线
FEATURE_CSV = os.path.join(DATA_DIR, "features.csv")    # 波动率 + 三种去噪序列

# ---------- 数据区间 ----------
START_DATE = "2008-06-01"   # 多下载一年半，留给滚动窗口“热身”（256 天）
END_DATE = "2026-11-30"

# ---------- 样本切分（按时间，不能打乱） ----------
SAMPLE_START = "2010-01-01" # 样本从 2010 年开始（之前的数据只给滚动窗口热身）
TRAIN_END = "2020-12-31"    # 训练集：2010-01 ~ 2020-12
VALID_END = "2022-12-31"    # 验证集：2021-01 ~ 2022-12（选超参数、早停）
                            # 测试集：2023-01 ~ 数据末尾（只在最后看一次）

# ---------- 预测设置 ----------
HORIZON = 5        # 预测未来 5 个交易日的平均波动
SEQ_LEN = 22       # LSTM 每个样本看过去 22 天（约一个月）

# ---------- 小波去噪 ----------
WAVELET = "db4"    # Daubechies 4 小波
LEVEL = 3          # 分解 3 层
ROLL_WINDOW = 256  # 滚动去噪：每天只用过去 256 天

# ---------- 神经网络 ----------
SEEDS = list(range(10))   # 10 个随机种子
LSTM_HIDDEN = 32          # 默认值；会在验证集上从下面的候选里挑
HIDDEN_GRID = [16, 32, 64]
LSTM_LAYERS = 1
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
MAX_EPOCHS = 200
PATIENCE = 20             # 早停：验证集损失 20 轮不下降就停
