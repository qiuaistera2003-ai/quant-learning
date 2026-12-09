# -*- coding: utf-8 -*-
"""
公共函数：构造样本、模型定义、训练、评价指标、DM 检验。
03 号脚本会 import 这里的函数。
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.linear_model import LinearRegression

import config as C


# =====================================================================
# 一、构造样本
# =====================================================================
def load_samples(scheme, x=None, last_date=None):
    """
    按指定的预处理方案（raw / full / rolling）构造样本。
    返回一个字典，包含：
        dates   : 每个样本对应的日期 t
        seq     : LSTM/BP 输入，形状 (样本数, 22)，即 x_{t-21}, ..., x_t
        har     : HAR 输入，形状 (样本数, 3)，即 日/周/月 平均
        y       : 目标 ln(未来 5 日平均方差)
        naive   : 朴素基准预测 ln(过去 5 日平均方差)，永远用原始数据
        split   : 每个样本属于 train / valid / test
    可选参数（只有 04 号脚本用到）：
        x         : 直接给一条处理好的序列，代替 features.csv 里的列
        last_date : 只保留这一天及以前的样本
    """
    df = pd.read_csv(C.FEATURE_CSV, parse_dates=["date"])
    if x is None:
        x = df["x_" + scheme].values

    # 1) 滑动窗口：第 t 个样本 = x[t-21 .. t]（只含 t 及以前）
    L = C.SEQ_LEN
    seq = np.full((len(df), L), np.nan)
    for t in range(L - 1, len(df)):
        seq[t] = x[t - L + 1: t + 1]

    # 2) HAR 的三个输入：昨天(1 日)、过去一周(5 日)、过去一月(22 日) 的平均
    xs = pd.Series(x)
    har = np.column_stack([
        xs.values,
        xs.rolling(5).mean().values,
        xs.rolling(22).mean().values,
    ])

    # 3) 朴素基准：未来 5 天 = 过去 5 天（用原始方差）
    naive = np.log(df["sigma2"].rolling(C.HORIZON).mean().values)

    # 4) 只保留 2010 年以后、且输入和目标都不缺失的样本
    keep = (df["date"] >= C.SAMPLE_START).to_numpy().copy()
    keep &= ~np.isnan(seq).any(axis=1) & ~np.isnan(df["y"].values)
    if last_date is not None:
        keep &= (df["date"] <= last_date).to_numpy()

    dates = df["date"].values[keep]
    split = np.where(dates <= np.datetime64(C.TRAIN_END), "train",
             np.where(dates <= np.datetime64(C.VALID_END), "valid", "test"))

    # 5) “净化”(purge)：训练集最后 5 个样本的目标会落进验证集的日子，去掉；验证集同理
    split = split.astype(object)
    for name in ["train", "valid"]:
        idx = np.where(split == name)[0]
        split[idx[-C.HORIZON:]] = "drop"

    return {
        "dates": dates,
        "seq": seq[keep],
        "har": har[keep],
        "y": df["y"].values[keep],
        "naive": naive[keep],
        "split": split,
    }


# =====================================================================
# 二、模型
# =====================================================================
class LSTMNet(nn.Module):
    """LSTM：读入 22 天序列，取最后一个时刻的隐藏状态，接全连接层输出一个数"""

    def __init__(self, hidden=32, layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden,
                            num_layers=layers, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):            # x 形状 (batch, 22)
        x = x.unsqueeze(-1)          # -> (batch, 22, 1)，每个时刻 1 个特征
        out, _ = self.lstm(x)        # out 形状 (batch, 22, hidden)
        return self.fc(out[:, -1, :]).squeeze(-1)   # 只用最后一天的输出


class BPNet(nn.Module):
    """BP 神经网络（多层感知机）：把 22 天展平直接输入，一个隐藏层"""

    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(C.SEQ_LEN, hidden),
            nn.Tanh(),                # 课件里 BP 常用的 S 形激活函数
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_nn(model_name, data, hidden, seed, return_curve=False):
    """
    训练一个神经网络并返回它对全部样本的预测（已还原到原始尺度）。
    - 标准化参数只用训练集计算（避免偷看验证集/测试集）
    - 早停：验证集损失 PATIENCE 轮不下降就停，并恢复到最好的那一轮
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr = data["split"] == "train"
    va = data["split"] == "valid"

    # 1) 标准化（只用训练集的均值和标准差）
    mx, sx = data["seq"][tr].mean(), data["seq"][tr].std()
    my, sy = data["y"][tr].mean(), data["y"][tr].std()
    X = torch.tensor((data["seq"] - mx) / sx, dtype=torch.float32)
    Y = torch.tensor((data["y"] - my) / sy, dtype=torch.float32)
    Xtr, Ytr = X[tr], Y[tr]
    Xva, Yva = X[va], Y[va]

    # 2) 建模型
    if model_name == "LSTM":
        model = LSTMNet(hidden, C.LSTM_LAYERS)
    else:
        model = BPNet(hidden)
    opt = torch.optim.Adam(model.parameters(), lr=C.LEARNING_RATE)
    loss_fn = nn.MSELoss()

    # 3) 训练循环
    best_loss, best_state, wait = np.inf, None, 0
    curve = []
    g = torch.Generator().manual_seed(seed)
    for epoch in range(C.MAX_EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)   # 只在训练集内部打乱小批量顺序，不影响时间切分
        tr_loss = 0.0
        for i in range(0, len(Xtr), C.BATCH_SIZE):
            idx = perm[i: i + C.BATCH_SIZE]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), Ytr[idx])
            loss.backward()          # 反向传播
            opt.step()               # 更新权重
            tr_loss += loss.item() * len(idx)
        tr_loss /= len(Xtr)

        model.eval()
        with torch.no_grad():
            va_loss = loss_fn(model(Xva), Yva).item()
        curve.append((epoch + 1, tr_loss, va_loss))

        # 早停判断
        if va_loss < best_loss - 1e-6:
            best_loss, wait = va_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= C.PATIENCE:
                break

    # 4) 恢复最好的权重，对全部样本预测，再还原到原始尺度
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(X).numpy() * sy + my
    if return_curve:
        return pred, best_loss, curve
    return pred, best_loss


def fit_har(data):
    """HAR 线性回归：y = b0 + b1*日 + b2*周 + b3*月，只用训练集估计系数"""
    tr = data["split"] == "train"
    reg = LinearRegression().fit(data["har"][tr], data["y"][tr])
    return reg.predict(data["har"]), reg


# =====================================================================
# 三、评价指标
# =====================================================================
def mse(y, p):
    return float(np.mean((y - p) ** 2))


def qlike(y, p):
    """
    QLIKE 损失（Patton 2011）：L = RV/h - ln(RV/h) - 1
    RV 是真实方差，h 是预测方差。低估波动率(h 偏小)时惩罚更重。
    """
    rv, h = np.exp(y), np.exp(p)
    return float(np.mean(rv / h - np.log(rv / h) - 1))


def r2_oos(y, p, p_bench):
    """样本外 R²：相对朴素基准，均方误差降低了百分之多少"""
    return 1 - mse(y, p) / mse(y, p_bench)


def dm_test(y, p1, p2, h=C.HORIZON):
    """
    Diebold-Mariano 检验（带 Harvey 等 1997 小样本修正）。
    原假设：两个预测一样准。
    d_t = e1^2 - e2^2；DM < 0 说明模型 1 更准。
    因为目标是未来 5 天的平均，相邻样本重叠，误差有自相关，
    所以长期方差用 Newey-West 估计：滞后 h-1 阶、Bartlett 权重 1-k/h，
    各阶自协方差统一除以样本数 T（这样方差一定为正）。
    """
    d = (y - p1) ** 2 - (y - p2) ** 2
    T = len(d)
    dbar = d.mean()
    dc = d - dbar
    var = np.sum(dc * dc) / T
    for k in range(1, h):
        gk = np.sum(dc[k:] * dc[:-k]) / T
        var += 2 * (1 - k / h) * gk
    dm = dbar / np.sqrt(var / T)
    # Harvey-Leybourne-Newbold 修正，再用自由度 T-1 的 t 分布算双侧 p 值
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=T - 1)
    return float(stat), float(p)
