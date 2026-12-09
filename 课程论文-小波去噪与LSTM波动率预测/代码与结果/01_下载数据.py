# -*- coding: utf-8 -*-
"""
第 1 步：下载沪深 300 指数日线数据
====================================
数据源：baostock（免费、不用注册）
输出：data/csi300.csv，包含 日期、开盘、最高、最低、收盘、成交量

运行方法（在本文件夹里）：
    .venv/bin/python 01_下载数据.py
"""
import os
import baostock as bs
import pandas as pd

import config as C

os.makedirs(C.DATA_DIR, exist_ok=True)

# 1. 登录 baostock（匿名登录，不需要账号密码）
lg = bs.login()
if lg.error_code != "0":
    raise RuntimeError("baostock 登录失败：" + lg.error_msg)

# 2. 查询沪深 300 指数（代码 sh.000300）的日线
#    frequency="d" 表示日线；指数没有复权问题，adjustflag 用默认值即可
rs = bs.query_history_k_data_plus(
    "sh.000300",
    "date,open,high,low,close,volume",
    start_date=C.START_DATE,
    end_date=C.END_DATE,
    frequency="d",
)
if rs.error_code != "0":
    raise RuntimeError("查询失败：" + rs.error_msg)

# 3. 把查询结果一行一行取出来，放进表格（DataFrame）
rows = []
while rs.next():
    rows.append(rs.get_row_data())
bs.logout()

df = pd.DataFrame(rows, columns=rs.fields)

# 4. baostock 返回的都是字符串，转成数字和日期
for col in ["open", "high", "low", "close", "volume"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df["date"] = pd.to_datetime(df["date"])

# 5. 简单清洗：去掉缺失值、去掉最高价<=0 的异常行
df = df.dropna()
df = df[(df["high"] > 0) & (df["low"] > 0)]
df = df.sort_values("date").reset_index(drop=True)

df.to_csv(C.RAW_CSV, index=False)
print(f"下载完成：{len(df)} 个交易日，{df['date'].iloc[0].date()} 至 {df['date'].iloc[-1].date()}")
print("已保存到", C.RAW_CSV)
print(df.tail())
