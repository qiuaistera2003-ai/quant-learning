# -*- coding: utf-8 -*-
"""
第 3 步：训练全部模型，算指标，做显著性检验
==========================================
实验流程：
  (1) 在验证集上为 LSTM 和 BP 选隐藏层大小（只用原始数据，测试集完全不碰）
  (2) 3 种预处理 × {HAR, BP, LSTM}，神经网络各跑 10 个随机种子
  (3) 在测试集上算 MSE、样本外 R²、QLIKE，并做 Diebold-Mariano 检验

输出（results 文件夹）：
  超参数选择.csv          验证集上不同隐藏层大小的损失
  全部运行明细.csv        每个模型、每个种子、每个数据集的指标
  表1_模型对比.csv        原始数据下 朴素/HAR/BP/LSTM 的对比
  表2_预处理对比.csv      三种小波预处理 × 三个模型（测试集）
  表3_DM检验.csv          显著性检验
  测试集预测值.csv        画图用
  训练曲线.csv            画图用
  结果汇总.md             以上表格的可读版本
"""
import os
import time
import numpy as np
import pandas as pd

import config as C
import utils as U

os.makedirs(C.RESULT_DIR, exist_ok=True)
SCHEMES = {"raw": "不去噪", "full": "全样本去噪", "rolling": "滚动去噪"}
SPLITS = {"valid": "验证集", "test": "测试集"}
t0 = time.time()

# 先把三种方案的样本都构造好
data = {s: U.load_samples(s) for s in SCHEMES}
d0 = data["raw"]
mask = {k: d0["split"] == k for k in SPLITS}
y = d0["y"]
naive = d0["naive"]
# 三种方案的样本日期必须完全一致，才能公平比较
for s in SCHEMES:
    assert (data[s]["dates"] == d0["dates"]).all()
print("样本数：", {k: int(v.sum()) for k, v in mask.items()}, "训练集", int((d0["split"] == "train").sum()))


def metrics(pred, k):
    """在数据集 k（valid/test）上算三个指标"""
    m = mask[k]
    return {
        "MSE": U.mse(y[m], pred[m]),
        "R2_oos": U.r2_oos(y[m], pred[m], naive[m]),
        "QLIKE": U.qlike(y[m], pred[m]),
    }


# =====================================================================
# (1) 选超参数：隐藏层大小，只看验证集
# =====================================================================
print("\n(1) 在验证集上选隐藏层大小 ...")
grid_rows = []
best_hidden = {}
for model in ["BP", "LSTM"]:
    for h in C.HIDDEN_GRID:
        losses = [U.train_nn(model, d0, h, seed)[1] for seed in C.SEEDS[:5]]
        grid_rows.append({"模型": model, "隐藏单元数": h,
                          "验证集损失(标准化MSE)均值": np.mean(losses),
                          "标准差": np.std(losses)})
        print(f"   {model:4s} hidden={h:3d}  验证损失 {np.mean(losses):.4f} ± {np.std(losses):.4f}")
    g = [r for r in grid_rows if r["模型"] == model]
    best_hidden[model] = min(g, key=lambda r: r["验证集损失(标准化MSE)均值"])["隐藏单元数"]
pd.DataFrame(grid_rows).to_csv(os.path.join(C.RESULT_DIR, "超参数选择.csv"),
                               index=False, encoding="utf-8-sig")
print("   选中：", best_hidden)

# =====================================================================
# (2) 训练全部模型
# =====================================================================
print("\n(2) 训练 3 种预处理 × {HAR, BP, LSTM}，神经网络各 10 个种子 ...")
run_rows = []          # 每次运行的指标
preds = {}             # 每个(模型, 方案)的预测值；神经网络取 10 个种子的平均
preds[("朴素基准", "raw")] = naive
curve_example = None

for s, s_cn in SCHEMES.items():
    d = data[s]
    # HAR：线性回归，没有随机性，跑一次即可
    p_har, reg = U.fit_har(d)
    preds[("HAR", s)] = p_har
    for k in SPLITS:
        run_rows.append({"模型": "HAR", "预处理": s_cn, "种子": "-", "数据集": SPLITS[k], **metrics(p_har, k)})
    print(f"   HAR  [{s_cn}] 系数(日,周,月) = {np.round(reg.coef_, 3)}")

    for model in ["BP", "LSTM"]:
        seed_preds = []
        for seed in C.SEEDS:
            if model == "LSTM" and s == "raw" and seed == 0:
                p, _, curve_example = U.train_nn(model, d, best_hidden[model], seed, return_curve=True)
            else:
                p, _ = U.train_nn(model, d, best_hidden[model], seed)
            seed_preds.append(p)
            for k in SPLITS:
                run_rows.append({"模型": model, "预处理": s_cn, "种子": seed, "数据集": SPLITS[k], **metrics(p, k)})
        preds[(model, s)] = np.mean(seed_preds, axis=0)   # 10 个种子平均，作为该配置的代表预测
        te = [r["R2_oos"] for r in run_rows if r["模型"] == model and r["预处理"] == s_cn and r["数据集"] == "测试集"]
        print(f"   {model:4s} [{s_cn}] 测试集 R2_oos = {np.mean(te):.3f} ± {np.std(te):.3f}   ({time.time()-t0:.0f}s)")

for k in SPLITS:
    run_rows.append({"模型": "朴素基准", "预处理": "不去噪", "种子": "-", "数据集": SPLITS[k], **metrics(naive, k)})
runs = pd.DataFrame(run_rows)
runs.to_csv(os.path.join(C.RESULT_DIR, "全部运行明细.csv"), index=False, encoding="utf-8-sig")


# =====================================================================
# (3) 汇总表格
# =====================================================================
def summarize(df):
    """按 模型×预处理×数据集 汇总：均值，以及神经网络 10 个种子的标准差"""
    g = df.groupby(["模型", "预处理", "数据集"], sort=False)
    out = g[["MSE", "R2_oos", "QLIKE"]].mean()
    std = g[["MSE", "R2_oos", "QLIKE"]].std().fillna(0)
    for c in ["MSE", "R2_oos", "QLIKE"]:
        out[c + "_std"] = std[c]
    return out.reset_index()


order_model = {"朴素基准": 0, "HAR": 1, "BP": 2, "LSTM": 3}
order_scheme = {"不去噪": 0, "全样本去噪": 1, "滚动去噪": 2}

# 表 1：原始数据下四个模型（验证集 + 测试集）
t1 = summarize(runs[runs["预处理"] == "不去噪"])
t1 = t1.sort_values(["数据集", "模型"], key=lambda c: c.map(order_model) if c.name == "模型" else c)
t1.to_csv(os.path.join(C.RESULT_DIR, "表1_模型对比.csv"), index=False, encoding="utf-8-sig")

# 表 2：三种预处理 × 三个模型（测试集）
t2 = summarize(runs[(runs["数据集"] == "测试集") & (runs["模型"] != "朴素基准")])
t2 = t2.sort_values(["模型", "预处理"], key=lambda c: c.map(order_model) if c.name == "模型" else c.map(order_scheme))
t2.to_csv(os.path.join(C.RESULT_DIR, "表2_预处理对比.csv"), index=False, encoding="utf-8-sig")

# 表 3：DM 检验（测试集，神经网络用 10 个种子的平均预测）
te = mask["test"]
pairs = [
    ("LSTM", "raw", "朴素基准", "raw", "LSTM 是否胜过朴素基准"),
    ("LSTM", "raw", "HAR", "raw", "LSTM 是否胜过 HAR"),
    ("LSTM", "raw", "BP", "raw", "LSTM 是否胜过 BP"),
    ("BP", "raw", "HAR", "raw", "BP 是否胜过 HAR"),
]
for m in ["HAR", "BP", "LSTM"]:
    pairs.append((m, "full", m, "raw", f"{m}：全样本去噪 vs 不去噪"))
    pairs.append((m, "rolling", m, "raw", f"{m}：滚动去噪 vs 不去噪"))
    pairs.append((m, "full", m, "rolling", f"{m}：全样本去噪 vs 滚动去噪"))
dm_rows = []
for m1, s1, m2, s2, desc in pairs:
    p1, p2 = preds[(m1, s1)][te], preds[(m2, s2)][te]
    stat, p = U.dm_test(y[te], p1, p2)
    dm_rows.append({"比较": desc, "模型1": f"{m1}({SCHEMES[s1]})", "模型2": f"{m2}({SCHEMES[s2]})",
                    "MSE1": U.mse(y[te], p1), "MSE2": U.mse(y[te], p2),
                    "DM统计量": stat, "p值": p,
                    "结论(5%)": ("模型1显著更准" if stat < 0 else "模型2显著更准") if p < 0.05 else "无显著差异"})
t3 = pd.DataFrame(dm_rows)
t3.to_csv(os.path.join(C.RESULT_DIR, "表3_DM检验.csv"), index=False, encoding="utf-8-sig")

# 预测值和训练曲线，留给 04 号脚本画图
pred_df = pd.DataFrame({"date": d0["dates"], "split": d0["split"], "y": y})
for (m, s), p in preds.items():
    pred_df[f"{m}_{s}"] = p
pred_df.to_csv(os.path.join(C.RESULT_DIR, "测试集预测值.csv"), index=False)
pd.DataFrame(curve_example, columns=["epoch", "train_loss", "valid_loss"]).to_csv(
    os.path.join(C.RESULT_DIR, "训练曲线.csv"), index=False)


# =====================================================================
# (4) 写一份可读的 Markdown 汇总
# =====================================================================
def fmt(df, cols):
    """把 均值±标准差 拼成字符串，方便贴进论文"""
    out = df.copy()
    for c in cols:
        out[c] = [f"{a:.4f} ± {b:.4f}" if b > 0 else f"{a:.4f}" for a, b in zip(df[c], df[c + "_std"])]
    return out[["模型", "预处理", "数据集"] + cols]


cols = ["MSE", "R2_oos", "QLIKE"]
# 汇总表里 p 值很小时用科学计数法显示（否则会显示成 0.0000）；CSV 保留原始精度
t3_md = t3.copy()
for c in ["MSE1", "MSE2", "DM统计量"]:
    t3_md[c] = t3_md[c].map(lambda v: f"{v:.4f}")
t3_md["p值"] = t3_md["p值"].map(lambda v: f"{v:.2e}" if v < 1e-3 else f"{v:.4f}")
with open(os.path.join(C.RESULT_DIR, "结果汇总.md"), "w", encoding="utf-8") as f:
    f.write("# 实验结果汇总（由 03_训练与评估.py 自动生成）\n\n")
    f.write(f"- 样本：训练 {int((d0['split']=='train').sum())}，验证 {int(mask['valid'].sum())}，"
            f"测试 {int(mask['test'].sum())} 个交易日\n")
    f.write(f"- 选中的隐藏单元数：BP = {best_hidden['BP']}，LSTM = {best_hidden['LSTM']}\n")
    f.write("- 神经网络为 10 个随机种子的 均值 ± 标准差；R2_oos 相对朴素基准；MSE 在对数方差尺度上\n\n")
    f.write("## 表 1 模型对比（不去噪）\n\n" + fmt(t1, cols).to_markdown(index=False) + "\n\n")
    f.write("## 表 2 小波预处理对比（测试集）\n\n" + fmt(t2, cols).to_markdown(index=False) + "\n\n")
    f.write("## 表 3 Diebold-Mariano 检验（测试集，神经网络取 10 种子平均预测）\n\n"
            + t3_md.to_markdown(index=False, disable_numparse=True) + "\n")

print(f"\n全部完成，用时 {time.time()-t0:.0f} 秒。结果见 results 文件夹。")
print("\n表 2（测试集）:")
print(fmt(t2, cols).to_string(index=False))
print("\n表 3:")
print(t3[["比较", "DM统计量", "p值", "结论(5%)"]].to_string(index=False))
