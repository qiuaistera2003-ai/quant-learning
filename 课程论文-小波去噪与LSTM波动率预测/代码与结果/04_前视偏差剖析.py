# -*- coding: utf-8 -*-
"""
第 4 步（稳健性实验）：每“偷看”一天未来，精度涨多少？
====================================================
03 号脚本里，“全样本去噪”和“滚动去噪”有两处不同：
  ① 前者用到了未来数据；② 前者的窗口长度（整段 4000 多天）和阈值也不同。
为了说明精度差距确实来自 ①，这里固定窗口长度 256 天、阈值算法不变，
只改变窗口“往未来多伸出去 k 天”：
    k = 0   ：窗口 [t-255, t]，就是 03 号里的滚动去噪（不偷看）
    k = 5   ：窗口 [t-250, t+5]，取窗口里第 t 天对应的值（偷看 5 天）
    k = 128 ：窗口以 t 为中心（偷看 128 天），效果接近全样本去噪
如果精度随 k 上升，并且 k=0 时与不去噪相当，就说明虚高的精度主要来自前视偏差。
（注意：窗口移动后参与计算的数据变了，阈值的数值也会跟着变，所以这里固定的是窗口长度和阈值计算规则，不是阈值本身。）

输出：results/前视偏差剖析.csv，figures 由 05 号脚本画
"""
import os
import time
import numpy as np
import pandas as pd

import config as C
import utils as U
from importlib import import_module

denoise = import_module("02_波动率与小波去噪").wavelet_denoise   # 复用 02 号里的去噪函数

K_LIST = [0, 1, 2, 3, 5, 10, 20, 64, 128]
N_SEEDS = 3          # 稳健性实验只跑 3 个种子，节省时间
W = C.ROLL_WINDOW
t0 = time.time()

df = pd.read_csv(C.FEATURE_CSV, parse_dates=["date"])
x = df["x_raw"].values
n = len(x)

# 公共样本：所有 k 都必须有值，所以测试集末尾少掉 max(K) 天
last_date = df["date"].iloc[n - 1 - max(K_LIST) - C.HORIZON]

hidden = pd.read_csv(os.path.join(C.RESULT_DIR, "超参数选择.csv"))
best = hidden.loc[hidden.groupby("模型")["验证集损失(标准化MSE)均值"].idxmin()].set_index("模型")["隐藏单元数"]

rows = []
for k in K_LIST:
    # 构造“偷看 k 天”的去噪序列
    xk = np.full(n, np.nan)
    for t in range(W - 1 - k, n - k):
        seg = x[t + k - W + 1: t + k + 1]      # 窗口最后一天是 t+k
        xk[t] = denoise(seg)[W - 1 - k]        # 取窗口里对应第 t 天的那个点

    d = U.load_samples("leak", x=xk, last_date=last_date)
    te = d["split"] == "test"
    yt, nv = d["y"][te], d["naive"][te]

    p_har, _ = U.fit_har(d)
    rows.append({"偷看天数k": k, "模型": "HAR", "种子": "-", "R2_oos": U.r2_oos(yt, p_har[te], nv),
                 "MSE": U.mse(yt, p_har[te])})
    for model in ["BP", "LSTM"]:
        for seed in range(N_SEEDS):
            p, _ = U.train_nn(model, d, int(best[model]), seed)
            rows.append({"偷看天数k": k, "模型": model, "种子": seed,
                         "R2_oos": U.r2_oos(yt, p[te], nv), "MSE": U.mse(yt, p[te])})
    r = pd.DataFrame(rows)
    r = r[r["偷看天数k"] == k].groupby("模型")["R2_oos"].mean()
    print(f"k={k:3d}  测试集 R2_oos: HAR {r['HAR']:.3f}  BP {r['BP']:.3f}  LSTM {r['LSTM']:.3f}   ({time.time()-t0:.0f}s)")

# 作为参照：同一公共样本上，不去噪 和 全样本去噪 的结果
for s in ["raw", "full"]:
    d = U.load_samples(s, last_date=last_date)
    te = d["split"] == "test"
    p_har, _ = U.fit_har(d)
    rows.append({"偷看天数k": s, "模型": "HAR", "种子": "-",
                 "R2_oos": U.r2_oos(d["y"][te], p_har[te], d["naive"][te]), "MSE": U.mse(d["y"][te], p_har[te])})
    for model in ["BP", "LSTM"]:
        for seed in range(N_SEEDS):
            p, _ = U.train_nn(model, d, int(best[model]), seed)
            rows.append({"偷看天数k": s, "模型": model, "种子": seed,
                         "R2_oos": U.r2_oos(d["y"][te], p[te], d["naive"][te]), "MSE": U.mse(d["y"][te], p[te])})

out = pd.DataFrame(rows)
out.to_csv(os.path.join(C.RESULT_DIR, "前视偏差剖析.csv"), index=False, encoding="utf-8-sig")
print(f"\n测试样本：2023-01 至 {last_date.date()}，共 {int(te.sum())} 天")
print(out.groupby(["偷看天数k", "模型"], sort=False)["R2_oos"].mean().unstack().round(3))
print(f"完成，用时 {time.time()-t0:.0f} 秒")
