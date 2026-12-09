# -*- coding: utf-8 -*-
"""
第 2 步：计算每日波动率，并做三种小波预处理
==========================================
1) Parkinson 日方差：sigma2_t = (ln H - ln L)^2 / (4 ln2)
2) 取对数 x_t = ln(sigma2_t)，让分布更接近正态
3) 三种预处理（都作用在 x_t 上）：
   raw    : 不去噪
   full   : 全样本去噪 —— 对 2008~2026 整段一次性做小波去噪（会偷看未来！）
   rolling: 滚动去噪   —— 每天 t 只用 t 及以前 256 天的数据去噪，只保留最后一个点
4) 预测目标 y_t = ln( t+1 ~ t+5 日 sigma2 的平均值 )
   注意：目标永远用原始（未去噪）数据计算，三种方案比的是“谁的输入更好”。

输出：data/features.csv
"""
import numpy as np
import pandas as pd
import pywt

import config as C


def wavelet_denoise(x, wavelet=C.WAVELET, level=C.LEVEL):
    """
    小波阈值去噪（Donoho 1995 的通用阈值 + 软阈值）。
    步骤：分解 -> 对细节系数做软阈值 -> 重构
    """
    # 1. 多层小波分解：coeffs = [cA3, cD3, cD2, cD1]
    #    cA 是低频“近似”部分（趋势），cD 是各层高频“细节”部分（噪声主要在这里）
    coeffs = pywt.wavedec(x, wavelet, level=level)

    # 2. 用最细一层细节系数 cD1 估计噪声标准差（中位数绝对偏差 / 0.6745）
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    # 3. 通用阈值 lambda = sigma * sqrt(2 ln n)
    lam = sigma * np.sqrt(2 * np.log(len(x)))

    # 4. 只对细节系数做软阈值：绝对值小于 lam 的置 0，大于 lam 的向 0 收缩 lam
    new_coeffs = [coeffs[0]] + [pywt.threshold(c, lam, mode="soft") for c in coeffs[1:]]

    # 5. 重构信号；重构长度可能多 1 个点，截到原长度
    return pywt.waverec(new_coeffs, wavelet)[: len(x)]


def rolling_denoise(x, window=C.ROLL_WINDOW):
    """
    滚动（因果）去噪：第 t 天只拿 x[t-window+1 .. t] 做去噪，只取结果的最后一个值。
    这样第 t 天的去噪值不包含任何 t 之后的信息。
    前 window-1 天数据不够，记为 NaN。
    """
    out = np.full(len(x), np.nan)
    for t in range(window - 1, len(x)):
        seg = x[t - window + 1: t + 1]
        out[t] = wavelet_denoise(seg)[-1]
    return out


if __name__ == "__main__":
    df = pd.read_csv(C.RAW_CSV, parse_dates=["date"])

    # ---------- 1. Parkinson 日方差 ----------
    df["sigma2"] = (np.log(df["high"]) - np.log(df["low"])) ** 2 / (4 * np.log(2))
    # 极少数日子最高价=最低价，方差为 0，取对数会出错；用一个很小的下限代替
    floor = df.loc[df["sigma2"] > 0, "sigma2"].min()
    df["sigma2"] = df["sigma2"].clip(lower=floor)
    # 日收益率（对数收益），画图和描述统计用
    df["ret"] = np.log(df["close"]).diff()

    # ---------- 2. 对数方差 ----------
    x = np.log(df["sigma2"].values)
    df["x_raw"] = x

    # ---------- 3. 两种小波去噪 ----------
    print("正在做全样本去噪 ...")
    df["x_full"] = wavelet_denoise(x)
    print(f"正在做滚动去噪（{len(x)} 天，每天做一次小波变换，约需几秒）...")
    df["x_rolling"] = rolling_denoise(x)

    # ---------- 4. 预测目标 ----------
    # 未来 5 天平均方差：先把 sigma2 往前挪 1 天，再取 5 天滚动平均，再整体往前挪 4 天
    # 等价于 y_t = ln( mean(sigma2_{t+1}, ..., sigma2_{t+5}) )
    fut_mean = df["sigma2"].shift(-1).rolling(C.HORIZON).mean().shift(-(C.HORIZON - 1))
    df["y"] = np.log(fut_mean)

    # 手工核对一个点，确认目标没有和输入重叠
    t = 1000
    check = np.log(df["sigma2"].iloc[t + 1: t + 1 + C.HORIZON].mean())
    assert abs(check - df["y"].iloc[t]) < 1e-12, "目标变量计算有误"

    df.to_csv(C.FEATURE_CSV, index=False)
    print("已保存到", C.FEATURE_CSV)

    # ---------- 5. 简单描述统计 ----------
    s = df[df["date"] >= C.SAMPLE_START]
    ann_vol = np.sqrt(s["sigma2"] * 252)  # 年化波动率，便于直观理解
    print("\n样本期 2010-01 起：", len(s), "个交易日")
    print("年化 Parkinson 波动率：均值 {:.1%}，中位数 {:.1%}，最大 {:.1%}".format(
        ann_vol.mean(), ann_vol.median(), ann_vol.max()))
    print("对数方差 x 与三种去噪序列的相关系数：")
    print(s[["x_raw", "x_full", "x_rolling"]].corr().round(3))
