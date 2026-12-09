# -*- coding: utf-8 -*-
"""
第 5 步：画论文用的全部图
========================
图片保存在 figures 文件夹，PNG（300 dpi，可直接插入 Word），文件名就是论文里的图号。
尺寸按华工学报要求：图宽小于 8 cm（双栏排版的一栏），图中文字用六号（7.5 磅）。
"""
import os
import numpy as np
import pandas as pd
import pywt
import matplotlib
matplotlib.use("Agg")                     # 不弹窗口，直接存文件
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch, Rectangle

import config as C

os.makedirs(C.FIG_DIR, exist_ok=True)

# ---------- 统一的画图风格 ----------
plt.rcParams.update({
    "font.family": ["Songti SC", "STHeiti", "Arial Unicode MS"],  # 中文字体（宋体，和学报正文一致）
    "mathtext.fontset": "stix",           # 公式字体接近 Times New Roman
    "axes.unicode_minus": False,          # 负号正常显示
    "font.size": 7.5,                     # 六号字
    "axes.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.4,
    "lines.linewidth": 0.9,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
CM = 1 / 2.54
W = 7.8 * CM                              # 图宽 7.8 cm
# 颜色：每种预处理方案固定一种颜色，全文统一
COL = {"raw": "#257de0", "full": "#f47230", "rolling": "#00b894", "gray": "#8c8c8c", "dark": "#333333"}
NAME = {"raw": "不去噪", "full": "全样本去噪", "rolling": "滚动去噪"}


def save(fig, name):
    path = os.path.join(C.FIG_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print("已保存", path)


feat = pd.read_csv(C.FEATURE_CSV, parse_dates=["date"])
feat = feat[feat["date"] >= C.SAMPLE_START].reset_index(drop=True)
pred = pd.read_csv(os.path.join(C.RESULT_DIR, "测试集预测值.csv"), parse_dates=["date"])
runs = pd.read_csv(os.path.join(C.RESULT_DIR, "全部运行明细.csv"))


# =====================================================================
# 图 1  对数方差与收益率的自相关函数（波动率有“记忆”，收益率没有）
# =====================================================================
def acf(x, nlags):
    x = x - x.mean()
    c0 = np.dot(x, x) / len(x)
    return np.array([np.dot(x[k:], x[:-k]) / len(x) / c0 for k in range(1, nlags + 1)])


lags = 60
fig, ax = plt.subplots(figsize=(W, 4.5 * CM))
band = 1.96 / np.sqrt(len(feat))
ax.axhspan(-band, band, color="#e0e0e0", lw=0, zorder=0, label="95% 置信带")
ax.bar(np.arange(1, lags + 1) - 0.2, acf(feat["x_raw"].values, lags), width=0.4,
       color=COL["raw"], label="对数方差 ln σ²")
ax.bar(np.arange(1, lags + 1) + 0.2, acf(feat["ret"].dropna().values, lags), width=0.4,
       color=COL["gray"], label="对数收益率")
ax.axhline(0, color=COL["dark"], lw=0.4)
ax.set_xlabel("滞后阶数 / 交易日")
ax.set_ylabel("自相关系数")
ax.legend(loc="upper right")
save(fig, "图1_自相关函数.png")


# =====================================================================
# 图 2  Mallat 算法三层分解示意图（画方框和箭头）
# =====================================================================
def box(ax, x, y, text, w=1.6, h=0.5, fc="#ffffff", ec=COL["dark"]):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fc, ec=ec, lw=0.6))
    ax.text(x, y, text, ha="center", va="center")


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops={"arrowstyle": "-|>", "lw": 0.6, "color": COL["dark"], "mutation_scale": 6,
                            "shrinkA": 0, "shrinkB": 0})


fig, ax = plt.subplots(figsize=(W, 4.4 * CM))
ax.set_xlim(0, 9)
ax.set_ylim(0.1, 4.0)
ax.axis("off")
box(ax, 1.0, 3.6, "原始序列 $x$", w=1.9)
px, py = 1.0, 3.6
for j in range(1, 4):
    dx, ax_ = px, px + 2.3          # 细节放在正下方，近似放在右下方
    y = py - 1.0
    box(ax, dx, y, f"细节 $D_{j}$", fc="#f2f2f2", ec=COL["gray"])
    box(ax, ax_, y, f"近似 $A_{j}$", fc="#e8f1fc", ec=COL["raw"])
    arrow(ax, dx, py - 0.25, dx, y + 0.25)
    ax.text(dx - 0.1, py - 0.5, "$g$↓2", ha="right", va="center", fontsize=6.5)
    arrow(ax, px + 0.5, py - 0.25, ax_ - 0.3, y + 0.25)
    ax.text((px + ax_) / 2 + 0.35, py - 0.42, "$h$↓2", ha="left", va="center", fontsize=6.5)
    px, py = ax_, y
ax.text(0.1, 0.55, "$x = A_3 + D_3 + D_2 + D_1$", ha="left", va="center")
save(fig, "图2_Mallat分解示意.png")


# =====================================================================
# 图 3  LSTM 单元结构示意图
# =====================================================================
fig, ax = plt.subplots(figsize=(W, 4.7 * CM))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.set_aspect("equal")
ax.axis("off")
K = {"color": COL["dark"], "lw": 0.6}
ax.add_patch(FancyBboxPatch((1.0, 0.8), 8.0, 4.4, boxstyle="round,pad=0,rounding_size=0.3",
                            fc="#fafafa", ec=COL["gray"], lw=0.6))
# 细胞状态 c：贯穿顶部的“传送带”
ax.annotate("", xy=(9.9, 4.5), xytext=(0.1, 4.5),
            arrowprops={"arrowstyle": "-|>", "lw": 1.0, "color": COL["raw"], "mutation_scale": 7,
                        "shrinkA": 0, "shrinkB": 0})
ax.text(0.1, 4.65, "$c_{t-1}$", ha="left", va="bottom")
ax.text(9.9, 4.65, "$c_t$", ha="right", va="bottom")
# 输入：h_{t-1} 从左边进，x_t 从下边进，汇成一条总线
ax.plot([0.1, 6.6], [1.3, 1.3], **K)
ax.text(0.1, 1.42, "$h_{t-1}$", ha="left", va="bottom")
ax.plot([1.6, 1.6], [0.15, 1.3], **K)
ax.text(1.75, 0.3, "$x_t$", ha="left", va="center")
# 四个门
gates = [(2.4, "σ", "$f_t$"), (3.8, "σ", "$i_t$"), (5.2, "tanh", "$\\tilde{c}_t$"), (6.6, "σ", "$o_t$")]
for x, act, lab in gates:
    ax.plot([x, x], [1.3, 2.35], **K)
    ax.add_patch(Rectangle((x - 0.45, 2.35), 0.9, 0.5, fc="#fff4ec", ec=COL["full"], lw=0.6))
    ax.text(x, 2.6, act, ha="center", va="center", fontsize=6.5)
    ax.text(x + 0.1, 1.8, lab, ha="left", va="center", fontsize=7)


def circ(x, y, s):
    ax.add_patch(plt.Circle((x, y), 0.22, fc="white", ec=COL["dark"], lw=0.6, zorder=3))
    ax.text(x, y, s, ha="center", va="center", fontsize=7, zorder=4)


# 遗忘门：c_{t-1} × f_t
ax.plot([2.4, 2.4], [2.85, 4.28], **K)
circ(2.4, 4.5, "×")
# 输入门：i_t × c~_t，再加到细胞状态上
ax.plot([3.8, 3.8, 4.28], [2.85, 3.6, 3.6], **K)
ax.plot([5.2, 5.2, 4.72], [2.85, 3.6, 3.6], **K)
circ(4.5, 3.6, "×")
ax.plot([4.5, 4.5], [3.82, 4.28], **K)
circ(4.5, 4.5, "+")
# 输出门：h_t = o_t × tanh(c_t)
ax.plot([7.8, 7.8], [4.5, 3.8], **K)
ax.add_patch(Rectangle((7.4, 3.4), 0.8, 0.4, fc="white", ec=COL["dark"], lw=0.6))
ax.text(7.8, 3.6, "tanh", ha="center", va="center", fontsize=6.5)
ax.plot([7.8, 7.8], [3.4, 2.82], **K)
circ(7.8, 2.6, "×")
ax.plot([7.05, 7.58], [2.6, 2.6], **K)
ax.plot([7.8, 7.8], [2.38, 1.6], **K)
ax.annotate("", xy=(9.9, 1.6), xytext=(7.8, 1.6),
            arrowprops={"arrowstyle": "-|>", "lw": 0.6, "color": COL["dark"], "mutation_scale": 6,
                        "shrinkA": 0, "shrinkB": 0})
ax.text(9.9, 1.72, "$h_t$", ha="right", va="bottom")
save(fig, "图3_LSTM单元结构.png")


# =====================================================================
# 图 5  全样本去噪与滚动去噪的数据使用方式示意（图号按论文顺序）
# =====================================================================
def plot_windows():
    fig, ax = plt.subplots(figsize=(W, 3.6 * CM))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    t, x0, x1 = 6.2, 2.3, 9.8
    for y, lab in [(2.5, "全样本去噪"), (1.4, "滚动去噪")]:
        ax.text(0.0, y, lab, ha="left", va="center")
        ax.plot([x0, x1], [y, y], color="#cccccc", lw=0.6)
    ax.add_patch(Rectangle((x0, 2.25), x1 - x0, 0.5, fc=COL["full"], alpha=0.35, lw=0))
    ax.add_patch(Rectangle((t - 3.4, 1.15), 3.4, 0.5, fc=COL["rolling"], alpha=0.45, lw=0))
    ax.plot([t, t], [0.3, 2.95], color=COL["dark"], lw=0.7, ls="--")
    ax.text(8.0, 2.5, "含 $t$ 之后的数据", ha="center", va="center", fontsize=6.5)
    ax.text(t - 1.7, 1.4, "只用过去 256 天", ha="center", va="center", fontsize=6.5)
    ax.annotate("", xy=(x1, 0.3), xytext=(x0, 0.3),
                arrowprops={"arrowstyle": "-|>", "lw": 0.6, "color": COL["gray"], "mutation_scale": 6,
                            "shrinkA": 0, "shrinkB": 0})
    ax.text(t + 0.1, 0.62, "第 $t$ 天", ha="left", va="center", fontsize=6.5)
    ax.text(x1, 0.05, "时间", ha="right", va="center", fontsize=6.5)
    save(fig, "图5_两种去噪的数据窗口.png")


# =====================================================================
# 图 4  沪深 300 收盘价与年化波动率
# =====================================================================
fig, ax = plt.subplots(2, 1, figsize=(W, 6.5 * CM), sharex=True)
ax[0].plot(feat["date"], feat["close"], color=COL["dark"], lw=0.6)
ax[0].set_ylabel("收盘价 / 点")
ann = np.sqrt(feat["sigma2"] * 252) * 100
ax[1].plot(feat["date"], ann, color=COL["raw"], lw=0.35)
ax[1].set_ylabel("年化波动率 / %")
for a in ax:
    for d in [C.TRAIN_END, C.VALID_END]:
        a.axvline(pd.Timestamp(d), color=COL["gray"], ls="--", lw=0.5)
for x0, x1, txt in [("2010-01-01", C.TRAIN_END, "训练集"), (C.TRAIN_END, C.VALID_END, "验证集"),
                    (C.VALID_END, str(feat["date"].iloc[-1].date()), "测试集")]:
    mid = pd.Timestamp(x0) + (pd.Timestamp(x1) - pd.Timestamp(x0)) / 2
    ax[0].text(mid, 1.02, txt, ha="center", va="bottom", transform=ax[0].get_xaxis_transform())
ax[1].xaxis.set_major_locator(mdates.YearLocator(4))
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.align_ylabels(ax)
save(fig, "图4_收盘价与波动率.png")


plot_windows()

# =====================================================================
# 图 6  小波分解实例（db4，3 层），取 2015 年（含股灾）
# =====================================================================
seg = feat[(feat["date"] >= "2015-01-01") & (feat["date"] <= "2015-12-31")]
x = seg["x_raw"].values
coeffs = pywt.wavedec(x, C.WAVELET, level=C.LEVEL)
names = ["$A_3$", "$D_3$", "$D_2$", "$D_1$"]
parts = []
for i in range(len(coeffs)):
    keep = [c if j == i else np.zeros_like(c) for j, c in enumerate(coeffs)]
    parts.append(pywt.waverec(keep, C.WAVELET)[: len(x)])
fig, ax = plt.subplots(5, 1, figsize=(W, 8.5 * CM), sharex=True)
ax[0].plot(seg["date"], x, color=COL["dark"], lw=0.5)
ax[0].set_ylabel("$x$")
for i, (p, nm) in enumerate(zip(parts, names)):
    ax[i + 1].plot(seg["date"], p, color=COL["raw"] if i == 0 else COL["gray"], lw=0.5)
    ax[i + 1].set_ylabel(nm)
ax[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
ax[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m月"))
fig.align_ylabels(ax)
save(fig, "图6_小波分解实例.png")

# =====================================================================
# 图 7  三种预处理序列对比：全样本去噪在大波动来临“之前”就开始上升
# =====================================================================
win = feat[(feat["date"] >= "2024-08-26") & (feat["date"] <= "2024-10-31")]
fig, ax = plt.subplots(figsize=(W, 5.0 * CM))
ax.plot(win["date"], win["x_raw"], color=COL["gray"], lw=0.6, marker="o", ms=1.5, label="不去噪")
ax.plot(win["date"], win["x_full"], color=COL["full"], lw=1.3, label="全样本去噪")
ax.plot(win["date"], win["x_rolling"], color=COL["rolling"], lw=1.3, label="滚动去噪")
spike = pd.Timestamp("2024-09-24")
ax.axvline(spike, color=COL["dark"], ls=":", lw=0.6)
ax.text(spike, -5.75, " 9月24日", ha="left", va="top", fontsize=6.5)
ax.set_ylim(-11.6, -5.6)
ax.set_ylabel("ln σ²")
ax.legend(loc="upper left")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
save(fig, "图7_三种预处理序列对比.png")

# =====================================================================
# 图 8  测试集预测值与真实值（转回年化波动率，更直观）
# =====================================================================
te = pred[pred["split"] == "test"]
to_vol = lambda v: np.sqrt(np.exp(v) * 252) * 100
fig, ax = plt.subplots(2, 1, figsize=(W, 7.0 * CM), sharex=True, sharey=True)
for a, s, tag in zip(ax, ["rolling", "full"], ["(a)", "(b)"]):
    a.plot(te["date"], to_vol(te["y"]), color=COL["gray"], lw=0.45, label="真实值")
    a.plot(te["date"], to_vol(te["LSTM_" + s]), color=COL[s], lw=0.7, label=f"LSTM（{NAME[s]}）")
    a.set_ylabel("年化波动率 / %")
    a.set_ylim(0, 78)
    a.legend(loc="upper right")
    a.text(0.01, 0.97, tag, transform=a.transAxes, ha="left", va="top")
ax[1].xaxis.set_major_locator(mdates.YearLocator())
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
save(fig, "图9_测试集预测.png")

# =====================================================================
# 图 9  测试集样本外 R²：三个模型 × 三种预处理（误差棒 = 10 个种子的标准差）
# =====================================================================
r = runs[(runs["数据集"] == "测试集") & (runs["模型"].isin(["HAR", "BP", "LSTM"]))]
g = r.groupby(["模型", "预处理"])["R2_oos"].agg(["mean", "std"]).fillna(0)
models = ["HAR", "BP", "LSTM"]
fig, ax = plt.subplots(figsize=(W, 5.0 * CM))
w = 0.26
hatch = {"raw": "", "full": "////", "rolling": "...."}   # 加纹理，黑白打印也能分清
plt.rcParams["hatch.linewidth"] = 0.5
for i, s in enumerate(["raw", "full", "rolling"]):
    m = [g.loc[(md, NAME[s]), "mean"] for md in models]
    e = [g.loc[(md, NAME[s]), "std"] for md in models]
    xs = np.arange(3) + (i - 1) * w
    ax.bar(xs, m, width=w - 0.02, color=COL[s], hatch=hatch[s], edgecolor="white", lw=0,
           yerr=e, capsize=1.5, error_kw={"lw": 0.5}, label=NAME[s])
    for xx, mm in zip(xs, m):
        ax.text(xx, mm + 0.015, f"{mm:.2f}", ha="center", va="bottom", fontsize=6)
ax.set_xticks(range(3))
ax.set_xticklabels(models)
ax.set_ylabel("测试集样本外 $R^2$")
ax.set_ylim(0, 0.95)
ax.legend(loc="upper left", ncol=3)
save(fig, "图8_预处理对比柱状图.png")

# =====================================================================
# 图 10  前视偏差剖析：窗口每多“偷看”一天未来，R² 上升多少
# =====================================================================
lk_path = os.path.join(C.RESULT_DIR, "前视偏差剖析.csv")
if os.path.exists(lk_path):
    lk = pd.read_csv(lk_path)
    lk["偷看天数k"] = lk["偷看天数k"].astype(str)
    ks = [k for k in lk["偷看天数k"].unique() if k.isdigit()]
    mean = lk.groupby(["偷看天数k", "模型"])["R2_oos"].mean()
    fig, ax = plt.subplots(figsize=(W, 5.0 * CM))
    marker = {"HAR": "s", "BP": "^", "LSTM": "o"}
    color = {"HAR": COL["gray"], "BP": "#6a4ce2", "LSTM": COL["dark"]}
    for md in models:
        ax.plot(range(len(ks)), [mean[(k, md)] for k in ks], marker=marker[md], ms=3,
                color=color[md], label=md)
    ax.axhline(mean[("raw", "LSTM")], color=COL["dark"], ls=":", lw=0.6)
    ax.text(len(ks) - 1, mean[("raw", "LSTM")] + 0.015, "参照：不去噪（LSTM）", ha="right", va="bottom",
            fontsize=6.5)
    ax.set_ylim(0.15, 0.95)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks)
    ax.set_xlabel("去噪窗口伸入未来的天数 $k$")
    ax.set_ylabel("测试集样本外 $R^2$")
    ax.legend(loc="upper left")
    save(fig, "图10_前视偏差剖析.png")
else:
    print("没有找到 前视偏差剖析.csv，跳过图 10（先运行 04 号脚本）")

# =====================================================================
# 附图  LSTM 训练曲线（早停），论文正文未使用，供答辩或附录参考
# =====================================================================
cv = pd.read_csv(os.path.join(C.RESULT_DIR, "训练曲线.csv"))
best = cv.loc[cv["valid_loss"].idxmin()]
fig, ax = plt.subplots(figsize=(W, 4.5 * CM))
ax.plot(cv["epoch"], cv["train_loss"], color=COL["raw"], label="训练集")
ax.plot(cv["epoch"], cv["valid_loss"], color=COL["full"], label="验证集")
ax.axvline(best["epoch"], color=COL["gray"], ls="--", lw=0.5)
ax.text(best["epoch"], 0.55, f" 早停点：第 {int(best['epoch'])} 轮", ha="left", fontsize=6.5)
ax.set_xlabel("训练轮数")
ax.set_ylabel("损失（标准化 MSE）")
ax.legend()
save(fig, "附图_LSTM训练曲线.png")
