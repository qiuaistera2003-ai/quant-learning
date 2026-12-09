# -*- coding: utf-8 -*-
"""
生成课程论文 Word 文档（按华工学报模板排版）。
运行：../代码与结果/.venv/bin/python 生成论文.py
输出：课程论文_小波去噪与LSTM波动率预测.docx
图片取自 ../代码与结果/figures，数字取自 ../代码与结果/results（先运行一键运行.sh）。
"""
import os
from docx.enum.text import WD_ALIGN_PARAGRAPH
from 排版引擎 import Paper, SONG, KAI, TNR

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "代码与结果", "figures")
OUT = os.path.join(HERE, "课程论文_小波去噪与LSTM波动率预测.docx")
f = lambda name: os.path.join(FIG, name)

# 表5直接读代码输出的 DM 结果，避免论文和程序数字不一致
import csv
with open(os.path.join(HERE, "..", "代码与结果", "results", "表3_DM检验.csv"), encoding="utf-8-sig") as fh:
    DM = {r["比较"]: (float(r["DM统计量"]), float(r["p值"])) for r in csv.DictReader(fh)}


def dm_row(label, key):
    """把一行 DM 结果排成“比较内容、DM、p值”三列；负号用 U+2212"""
    stat, p = DM[key]
    s = f"{stat:.2f}".replace("-", "\u2212")
    return [label, s, "＜0.001" if p < 0.001 else f"{p:.3f}"]

P = Paper()

# =====================================================================
# 一、中文题目 → 中图分类号（单栏）
# =====================================================================
P.cn_title("基于LSTM神经网络的沪深300指数波动率预测——兼论小波去噪预处理中的前视偏差")
P.line("×××　×××　×××", size="小四")
P.line("（华南理工大学 土木与交通学院，广东 广州 510640）", size="五号", after=10.5)
P.labeled("摘　要：",
          "长短期记忆（LSTM）神经网络是金融波动率预测中常用的深度学习模型，但其相对简单基准模型的优势，以及“小波去噪＋神经网络”"
          "类研究所报告的高精度，都需要在严格的样本外检验下重新评估。以沪深300指数2010—2026年日频数据为对象，用Parkinson极差估计量"
          "度量日方差，构建LSTM网络预测未来5个交易日Parkinson日方差均值的自然对数，以朴素模型、HAR模型和BP神经网络为基准，并比较"
          "不去噪、全样本小波去噪和仅用历史数据的滚动小波去噪3种输入预处理方案。结果表明：在2023年1月至2026年11月的样本外测试中，"
          "LSTM在对数方差尺度上的均方误差比朴素模型降低约24%（Diebold-Mariano检验p＜0.001），但与HAR模型、BP神经网络无显著差异；"
          "全样本去噪使3种模型的样本外R²由约0.24虚增至约0.70，而不含未来信息的滚动去噪没有带来显著提升；固定窗口长度与阈值规则、"
          "仅让去噪窗口向未来延伸1个交易日，样本外R²即由0.23升至0.45。研究表明，LSTM能有效预测波动率但难以超越HAR等简单基准，"
          "全样本小波去噪带来的精度提升主要来自前视偏差，用于预测的信号预处理必须满足因果性。")
P.labeled("关键词：", "长短期记忆网络；波动率预测；小波阈值去噪；前视偏差；沪深300指数")
P.labeled("中图分类号：", "F830.91；TP183", text_font=(SONG, TNR), after=10.5)

# =====================================================================
# 二、正文 → 参考文献（双栏）
# =====================================================================
P.new_section(2)

# ---------------------------------------------------------------- 1 引言
P.h1("1　引言")
P.p("波动率（volatility）衡量资产价格变动的剧烈程度，通常定义为对数收益率的标准差。在期权定价中，波动率是Black-Scholes公式里"
    "唯一不能直接观测的参数；在风险管理中，风险价值（VaR）、仓位控制和组合风险预算都以波动率预测为输入^{[1-2]}。与收益率本身"
    "几乎不可预测不同，波动率具有显著的“聚集”特征：大幅波动之后往往跟随大幅波动，小幅波动之后往往跟随小幅波动^{[3-4]}。"
    "这使波动率成为金融时间序列中少数可以被有效预测的对象，也为人工神经网络等数据驱动方法提供了用武之地。")
P.p("人工神经网络不需要预先设定变量之间的函数形式，能够从数据中学习非线性关系，是工程数据处理和预测中最常用的工具之一。"
    "早期研究多采用BP神经网络，把过去若干天的数据作为一个向量输入；长短期记忆（long short-term memory，LSTM）网络则通过门控结构"
    "逐日读取序列、保留长期信息，更符合波动率“长记忆”的特点，近年来被广泛用于金融预测，并常与小波变换、GARCH类模型等结合使用^{[6-7]}。"
    "然而，波动率预测领域存在一个公认难以超越的简单基准：只用日、周、月平均波动做线性回归的HAR模型（见2.1.3节）。LSTM这类参数"
    "上万的网络在严格的样本外检验中能否胜过它，是评价神经网络实际价值的关键。")
P.p("在神经网络之前加入小波去噪，是另一类常见做法。在土木工程的结构健康监测中，先用小波变换去除传感器信号中的高频噪声、"
    "再用神经网络识别损伤，是一种成熟的处理流程^{[5]}。这一流程被大量移植到金融预测中，并报告了很高的预测精度^{[6]}。"
    "然而，这类研究大多对**整段样本一次性**做小波去噪，然后再划分训练集和测试集。小波重构是一种双边滤波：某一天的去噪值"
    "由它前后若干天的原始数据共同决定，因而第t天的模型输入里已经混入了第t天之后才能知道的信息。金融研究把这种错误称为"
    "**前视偏差**（look-ahead bias），并视为回测中最常见、也最难察觉的错误^{[8]}。结构健康监测的离线诊断可以使用整段记录，"
    "但金融预测相当于在线监测，只能使用当时已有的数据。")
P.p("本文以沪深300指数为对象，用LSTM网络预测未来5个交易日的平均方差（取对数），重点回答两个问题：①在严格的样本外检验下，"
    "LSTM能否胜过朴素模型、HAR模型和BP神经网络；②“小波去噪＋神经网络”所报告的精度提升，有多少来自前视偏差。本文的主要工作有3点："
    "（1）在统一的数据切分、标准化和早停规则下比较4种模型，神经网络用10个随机种子重复训练，并用Diebold-Mariano检验判断差异是否显著；"
    "（2）在同一模型下对比不去噪、全样本去噪和只用历史数据的滚动去噪3种输入；（3）设计“偷看天数”剖析实验，在窗口长度和阈值规则"
    "不变的条件下逐日放开未来数据，定量刻画前视偏差的大小。为便于非金融专业的读者，第2节简要介绍所需的金融、小波和神经网络知识。")

# ---------------------------------------------------------------- 2 前置知识
P.h1("2　前置知识")
P.h2("2.1　金融基础")
P.h3("2.1.1　对数收益率与波动率")
P.p("设$P_t$为第t个交易日的收盘价。简单收益率$R_t=P_t/P_{t-1}-1$不能跨期相加，例如先涨10%再跌10%，净值变为0.99而不是1。"
    "量化研究在时间序列建模中通常使用对数收益率^{[9]}：")
P.eq(r"r_t=\ln\frac{P_t}{P_{t-1}}")
P.p(r"它具有可加性：第0天到第T天的总对数收益等于每天对数收益之和，即$\ln(P_T/P_0)=r_1+r_2+\cdots+r_T$。日收益率较小时，"
    r"$r_t\approx R_t$。")
P.p(r"波动率是对数收益率的标准差$\sigma$。若各日收益率独立同分布，n天收益之和的方差为$n\sigma^2$，标准差为$\sqrt{n}\sigma$，"
    "因此日波动率按交易日数的平方根换算为年化波动率：")
EQ_ANN = P.eq(r"\sigma_{\mathrm{ann}}=\sqrt{252}\,\sigma_{\mathrm{d}}")
P.p("其中252为一年的交易日数。按估计方法和用途的不同，常见的波动率有3种^{[10]}：①**历史波动率**，用过去一段时间的收益率计算；"
    "②**已实现波动率**（realized volatility），用某一时段内高频或日内数据估计该时段实际发生的波动；③**隐含波动率**"
    "（implied volatility），由期权的市场价格反推出的、使模型价格等于市场价格的波动率。本文预测的是未来5个交易日的已实现方差：以Parkinson估计量（2.1.2节）的5日算术平均度量，取自然对数后建模，它与已实现波动率只差一个平方根。")

P.h3("2.1.2　几何布朗运动与Parkinson极差估计量")
P.p("金融数学中最基本的股价模型是几何布朗运动（geometric Brownian motion）^{[10]}：")
P.eq(r"\mathrm{d}S=\mu S\,\mathrm{d}t+\sigma S\,\mathrm{d}W(t)")
P.p(r"其中$\mu$为漂移率，$\sigma$为波动率，$W(t)$为标准布朗运动。由伊藤引理，对数价格是漂移率为$\mu-\sigma^2/2$的布朗运动，"
    "价格本身服从对数正态分布。若只用每日收盘价估计方差，一天只有一个观测，噪声很大。"
    "Parkinson^{[11]}注意到当日最高价$H_t$与最低价$L_t$记录了价格路径的极差，包含了日内的波动信息。对于布朗运动，对数极差的平方"
    r"满足$\mathrm{E}[(\ln H_t-\ln L_t)^2]=4\ln 2\cdot\sigma^2$，由此得到日方差的估计量")
EQ_PARK = P.eq(r"\hat{\sigma}_t^2=\frac{(\ln H_t-\ln L_t)^2}{4\ln 2}")
P.p("在几何布朗运动假设下，该估计量的方差约为收盘价平方收益的1/5，即用同样多的天数可以得到精确得多的波动估计^{[11]}。"
    "A股实行涨跌幅限制，但沪深300指数日内极少触及极端，本文直接采用式（" + str(EQ_PARK) + "）。")

P.h3("2.1.3　波动率聚集与HAR模型")
P.p(r"图1给出了沪深300指数2010—2026年对数收益率和对数方差$\ln\hat{\sigma}_t^2$的自相关函数。对数收益率的自相关系数几乎全部落在"
    r"95%置信带$\pm1.96/\sqrt{T}$内，说明过去的收益率对未来收益率几乎没有线性预测力；而对数方差1阶自相关系数为0.475，到第60阶仍有"
    "0.172，衰减十分缓慢。这就是**波动率聚集**（volatility clustering）^{[9]}：收益率的方向不可预测，但收益率的“大小”高度可预测。"
    "GARCH模型^{[3-4]}是刻画这一现象的经典参数模型。")
P.fig(f("图1_自相关函数.png"), "对数方差与对数收益率的自相关函数", "Autocorrelation of log variance and log return")
P.p("Corsi^{[12]}提出的异质自回归（heterogeneous autoregressive，HAR）模型从另一个角度解释波动率的长记忆：市场上同时存在"
    "日内交易者、周度调仓的机构和月度配置的长期投资者，他们对不同时间尺度的波动作出反应。HAR模型用过去1日、5日、22日的平均波动"
    "对未来波动做线性回归：")
EQ_HAR = P.eq(r"y_t=\beta_0+\beta_1x_t+\beta_2m_t^{(5)}+\beta_3m_t^{(22)}+\varepsilon_t")
P.p(r"式中$x_t$为第t日的对数方差，$m_t^{(n)}$为$x_t$在最近n日（含第t日）的算术平均，n＝5、22分别对应周、月尺度。HAR结构简单、只有4个参数，却在大量实证中难以被复杂模型超越，"
    "因而成为波动率预测的标准基准^{[12-13]}。")

P.h3("2.1.4　前视偏差与样本外检验")
P.p("**前视偏差**是指在决策时用了当时还不知道的未来信息^{[8]}。典型表现包括：用当天收盘价算信号又按当天收盘价成交；"
    "用全样本的均值和标准差做标准化；用事后才确定的指数成分股名单回测等。它的危险在于总是让结果变好，因而很难被察觉。"
    "防范的基本做法是严格区分**样本内**（in-sample）与**样本外**（out-of-sample）：模型的设计、调参只能使用样本内数据，"
    "样本外数据在模型定型之前不能查看；任何数据处理步骤在第t天只能使用第t天及以前的数据^{[8]}。")

P.h2("2.2　小波分析理论")
P.h3("2.2.1　从傅里叶变换到小波变换")
P.p("傅里叶变换把信号分解为不同频率的正弦波，但正弦基在时间上无限延伸，无法回答“某个频率成分出现在什么时候”。金融波动率序列"
    r"恰恰是非平稳的：平静期与危机期的频率结构截然不同。小波变换改用一个在时间上局部化、均值为零的“小波”$\psi(t)$作基函数，"
    "通过伸缩和平移得到一族基函数。信号$x(t)$的连续小波变换为^{[14]}")
P.eq(r"W_x(a,b)=\frac{1}{\sqrt{|a|}}\int x(t)\,\psi^{*}\left(\frac{t-b}{a}\right)\mathrm{d}t")
P.p("其中$a$为尺度因子，$b$为平移因子，$*$表示复共轭。小尺度对应高频、时间分辨率高；大尺度对应低频、频率分辨率高。")

P.h3("2.2.2　离散小波变换与Mallat算法")
P.p(r"取$a=2^j$，$b=k2^j$，得到离散小波$\psi_{j,k}(t)=2^{-j/2}\psi(2^{-j}t-k)$。Mallat^{[15]}的多分辨率分析把信号空间分解为"
    r"一串嵌套的子空间：尺度函数$\phi(t)$张成的“近似空间”保留低频趋势，小波函数$\psi(t)$张成的“细节空间”保留高频成分。"
    "二者分别对应低通滤波器$h_n$和高通滤波器$g_n$。实际计算时不需要求出$\\phi$和$\\psi$的表达式，只需对离散序列反复做"
    "“滤波＋隔点抽取”，即Mallat算法：")
P.eq(r"c_{j+1,k}=\sum_n h_{n-2k}c_{j,n}")
P.eq(r"d_{j+1,k}=\sum_n g_{n-2k}c_{j,n}")
P.p("式中$c_{0,n}=x_n$为原始序列，$c_{j,k}$为第j层近似系数，$d_{j,k}$为第j层细节系数。每分解一层，序列长度减半，频带也减半。"
    "图2是三层分解的示意图，原始序列最终可以写成$x=A_3+D_3+D_2+D_1$，其中$A_3$为第3层近似（低频趋势），$D_j$为第j层细节。"
    "重构是分解的逆过程，同样由滤波器组完成。")
P.fig(f("图2_Mallat分解示意.png"), "Mallat算法三层分解示意", "Three-level decomposition by Mallat algorithm")
P.p("本文选用Daubechies小波db4^{[16]}。它是紧支撑的正交小波，滤波器长度为8，具有4阶消失矩，即"
    r"小波与0～3次幂函数$t^m$的乘积积分为零，因此能把3次以内的多项式趋势完全归入近似部分，适合刻画波动率这类缓慢变化的序列。"
    "图6给出了2015年（含股市异常波动期）对数方差序列的db4三层分解实例。")

P.h3("2.2.3　小波阈值去噪")
P.p("设观测序列由真实信号与噪声叠加而成：")
P.eq(r"x_n=f_n+e_n")
P.p("式中右端第1项为真实信号，第2项为噪声。正交小波变换后，信号的能量集中在少数大系数上，噪声则均匀分散在"
    "所有系数上。Donoho和Johnstone^{[17-18]}据此提出阈值去噪：把绝对值小于阈值的细节系数视为噪声置零。具体分3步：")
P.p("（1）用最细一层细节系数的中位数绝对偏差估计噪声标准差：")
P.eq(r"\hat{\sigma}_e=\frac{\mathrm{median}(|d_{1,k}|)}{0.6745}")
P.p(r"（2）取通用阈值$\lambda=\hat{\sigma}_e\sqrt{2\ln N}$，N为序列长度；（3）对各层细节系数作软阈值处理后重构：")
P.eq(r"\eta_\lambda(d)=\mathrm{sgn}(d)\,\max(|d|-\lambda,0)")
P.p(r"软阈值在去掉小系数的同时把大系数向零收缩$\lambda$，重构信号比硬阈值更光滑^{[18]}。")

P.h3("2.2.4　小波去噪为什么会引入未来信息")
P.p(r"重构值$\hat{f}_t$是近似系数和细节系数的线性组合，而每个系数又由原始序列的一段数据经多次滤波得到。对长度为L的滤波器做J层"
    "分解，第J层系数对应的等效滤波器长度约为$(2^J-1)(L-1)+1$。对db4（L＝8）作3层分解，该长度为50，即第t天的重构值约由"
    r"第t－49天到第t＋49天的原始数据共同决定^{[19]}。此外，通用阈值$\lambda$由全部样本的细节系数计算，也间接含有未来信息。因此，"
    "对整段序列一次性去噪后再切分样本，第t天的输入实际上“看到”了未来约两个月的数据。相反，在序列末端，可用的“未来”数据为零，"
    "小波变换只能用对称延拓补齐边界，这一边界效应使末端点的去噪效果打折扣^{[19]}。")

P.h2("2.3　神经网络理论")
P.h3("2.3.1　神经元与BP网络")
P.p(r"人工神经元模拟生物神经元的信息处理：对输入加权求和后经激活函数输出，$y=f(w_1x_1+\cdots+w_nx_n+b)$，其中$w_i$为连接权值，"
    r"$b$为偏置。常用激活函数有Sigmoid函数$\sigma(z)=1/(1+\mathrm{e}^{-z})$和双曲正切函数tanh。若干神经元分层连接构成多层前馈网络。"
    r"训练的目标是最小化均方误差损失")
P.eq(r"E=\frac{1}{2}\sum(\hat{y}-y)^2")
P.p(r"方法是梯度下降，即沿损失下降最快的方向反复修正权值：")
P.eq(r"w\leftarrow w-\eta\frac{\partial E}{\partial w}")
P.p(r"其中$\eta$为学习率。梯度用链式法则从输出层逐层向输入层传递计算，这就是误差反向传播（back propagation，BP）算法^{[20]}，"
    "相应的网络称为BP神经网络。BP网络把输入看作一个无序的向量，若要处理时间序列，只能把过去若干天的数据“展平”后一起输入，"
    "网络本身并不知道这些数据的先后顺序。")

P.h3("2.3.2　循环神经网络与LSTM")
P.p(r"循环神经网络（RNN）引入随时间传递的隐藏状态$h_t=\tanh(W_hh_{t-1}+W_xx_t+b)$，每一步都把上一步的“记忆”与当前输入结合，"
    r"天然适合序列数据。训练时把网络沿时间展开，再用反向传播计算梯度（BPTT）。但梯度要连乘许多个$\partial h_t/\partial h_{t-1}$，"
    "序列一长就会指数衰减或爆炸，使网络难以学到长期依赖。")
P.p("Hochreiter和Schmidhuber^{[21]}提出的LSTM在RNN中加入了一条“细胞状态”$c_t$，并用3个门控制信息的遗忘、写入和输出"
    r"（图3）。记$[h_{t-1},x_t]$为上一时刻隐藏状态与当前输入的拼接，$\odot$为逐元素相乘，则")
P.fig(f("图3_LSTM单元结构.png"), "LSTM单元结构", "Structure of an LSTM cell")
P.eq(r"f_t=\sigma(W_f[h_{t-1},x_t]+b_f)")
P.eq(r"i_t=\sigma(W_i[h_{t-1},x_t]+b_i)")
P.eq(r"\tilde{c}_t=\tanh(W_c[h_{t-1},x_t]+b_c)")
P.eq(r"c_t=f_t\odot c_{t-1}+i_t\odot\tilde{c}_t")
P.eq(r"o_t=\sigma(W_o[h_{t-1},x_t]+b_o)")
P.eq(r"h_t=o_t\odot\tanh(c_t)")
P.p(r"遗忘门$f_t$决定保留多少旧记忆，输入门$i_t$决定写入多少新信息$\tilde{c}_t$，输出门$o_t$决定输出多少记忆。由于细胞状态的"
    "更新是“相乘后相加”的形式，梯度可以沿$c_t$较为顺畅地向前传递，缓解了梯度消失。LSTM的训练仍然依靠反向传播，"
    "可以看作BP网络在时间维度上的推广。")

P.h3("2.3.3　训练中的关键技巧")
P.p("本文训练神经网络时采用3项常规做法：①**标准化**，输入和目标都减去训练集均值再除以训练集标准差，标准化参数只由训练集计算，"
    "否则同样会引入前视偏差；②**Adam优化器**^{[22]}，为每个参数自适应调整学习率；③**早停**，每轮训练后计算验证集损失，"
    "若连续20轮不再下降则停止训练，并恢复验证损失最小那一轮的权值，以防止过拟合。")

# ---------------------------------------------------------------- 3 方法
P.h1("3　数据与实验设计")
P.h2("3.1　数据来源与描述统计")
P.p("沪深300指数由沪深两市规模大、流动性好的300只股票组成，是A股最具代表性的宽基指数。本文用证券宝（baostock）开放接口获取"
    "该指数（代码sh.000300）2008年6月2日至2026年11月30日的日线开盘价、最高价、最低价和收盘价，共4495个交易日。其中2010年以前的"
    "数据只用于滚动去噪的初始窗口，建模样本自2010年1月起，共4105个交易日。")
P.fig(f("图4_收盘价与波动率.png"), "沪深300指数收盘价与年化Parkinson波动率", "Close price and annualized Parkinson volatility of CSI 300")
P.p("图4给出了收盘价和年化Parkinson波动率，可以清楚地看到2015年股市异常波动、2020年初疫情冲击和2024年9月下旬政策出台前后的"
    "波动率尖峰。表1为描述统计。日对数收益率呈负偏（偏度－0.56）和厚尾（峰度8.32，远大于正态分布的3），这正是金融收益率的典型特征^{[9]}；取对数后的方差序列偏度降至0.45、峰度3.37，接近正态分布，更适合作为神经网络的输入和输出。")
P.table("描述统计（2010-01—2026-11）", "Descriptive statistics (Jan 2010 to Nov 2026)",
        [["变量", "均值", "标准差", "偏度", "峰度", "最小值", "最大值"],
         ["收益率/%", "0.003", "1.36", "−0.56", "8.32", "−9.15", "8.14"],
         ["对数方差", "−9.61", "1.04", "0.45", "3.37", "−12.3", "−5.46"],
         ["年化波动率/%", "15.0", "9.62", "2.84", "16.6", "3.33", "103"]],
        [1.55, 1.0, 1.0, 1.0, 1.0, 1.05, 1.05],
        note="注：样本量为4105个交易日；收益率为日对数收益率；对数方差即$\\ln\\hat{\\sigma}_t^2$；年化波动率由式（" + str(EQ_ANN) + "）和式（" + str(EQ_PARK) + "）计算。")

P.h2("3.2　预测目标与输入")
P.p(r"记$x_t=\ln\hat{\sigma}_t^2$为第t日的对数方差。预测目标为未来5个交易日平均方差的对数：")
P.eq(r"y_t=\ln\left(\frac{1}{5}\sum_{i=1}^{5}\hat{\sigma}_{t+i}^2\right)")
P.p("目标只包含第t＋1至第t＋5日的数据，输入只包含第t日及以前的数据，二者在时间上不重叠。神经网络的输入为过去22个交易日"
    r"（约1个月）的序列$(x_{t-21},\cdots,x_t)$；HAR模型的输入为式（" + str(EQ_HAR) + r"）中的日、周、月均值。需要强调的是，3种预处理方案只改变输入$x$，"
    "预测目标$y_t$始终由原始数据计算，这样各方案比较的是“谁的输入更有信息量”，而不是“谁的目标更容易预测”。")

P.h2("3.3　3种小波预处理方案")
P.p("3种方案都作用于对数方差序列，小波函数、分解层数和阈值规则相同（db4、3层、通用阈值、软阈值），区别只在于使用哪些数据"
    "（图5）：")
P.p("（1）**不去噪**：直接使用原始序列$x_t$。")
P.p("（2）**全样本去噪**：对2008—2026年整段序列做一次小波阈值去噪，再切分训练、验证、测试集。这是文献中的常见做法，"
    "由2.2.4节的分析可知它含有未来信息。")
P.p(r"（3）**滚动去噪**：对每个交易日t，只取$(x_{t-255},\cdots,x_t)$共256个数据做小波阈值去噪，并只保留结果的最后一个值，记为"
    r"$\tilde{x}_t$。这样任何一天的去噪值都只依赖当天及以前的数据，相当于一个因果滤波器。")
P.fig(f("图5_两种去噪的数据窗口.png"), "全样本去噪与滚动去噪使用的数据", "Data used by full-sample and rolling denoising")

P.h2("3.4　预测模型")
P.p("除主模型LSTM外，本文设置3个对照模型：①**朴素模型**，以过去5日的平均方差作为未来5日的预测，即用第t－4日至第t日"
    r"平均方差的对数作为预测值，它是样本外R²的比较基准；②**HAR模型**，按式（" + str(EQ_HAR) + r"）用最小二乘法估计；"
    "③**BP神经网络**，把22日序列展平后输入单隐藏层前馈网络，用于检验LSTM的循环结构是否真正有用。神经网络的结构和训练参数见表2。"
    "隐藏单元数在验证集上从{16，32，64}中选取：BP网络对应的验证损失分别为0.365、0.367、0.364，LSTM分别为0.360、0.358、0.354，"
    "二者均选64。")
P.table("神经网络结构与训练参数", "Architecture and training settings of neural networks",
        [["项目", "BP神经网络", "LSTM"],
         ["输入", "22维向量（展平）", "长度22的序列"],
         ["隐藏层（1层）", "64个神经元，tanh", "64个LSTM单元"],
         ["输出层", "1个线性神经元", "1个线性神经元"],
         ["参数个数", "1537", "17217"],
         ["优化器/学习率", "Adam/0.001", "Adam/0.001"],
         ["批大小/最大轮数", "64/200", "64/200"],
         ["早停耐心", "20轮", "20轮"],
         ["随机种子", "10个", "10个"]],
        [2.45, 2.6, 2.6])

P.h2("3.5　样本划分与评价指标")
P.p("样本按时间顺序划分，不随机打乱：训练集为2010年1月至2020年12月（2669个样本），验证集为2021年1月至2022年12月（480个），"
    "测试集为2023年1月至2026年11月（941个）。验证集用于选择隐藏单元数和早停，测试集只在最后使用一次。由于目标覆盖未来5天，"
    "训练集和验证集末尾各删去5个样本，避免其目标落入下一段数据（即“净化”处理^{[8]}）。")
P.p(r"评价指标有3个。均方误差在对数尺度上计算：")
P.eq(r"\mathrm{MSE}=\frac{1}{n}\sum(y_t-\hat{y}_t)^2")
P.p(r"样本外R²衡量相对朴素模型的改进：")
P.eq(r"R^2_{\mathrm{oos}}=1-\frac{\sum(y_t-\hat{y}_t)^2}{\sum(y_t-\hat{y}_t^{\mathrm{naive}})^2}")
P.p("QLIKE损失对低估波动率的惩罚更重，是比较波动率预测的稳健损失函数^{[23]}：")
P.eq(r"\mathrm{QLIKE}=\frac{1}{n}\sum(q_t-\ln q_t-1)")
P.p(r"式中$q_t=\mathrm{RV}_t/h_t$，$\mathrm{RV}_t=\mathrm{e}^{y_t}$为实际方差，$h_t=\mathrm{e}^{\hat{y}_t}$为预测方差。两个预测孰优孰劣用Diebold-Mariano（DM）"
    r"检验^{[24]}判断：令损失差$d_t=e_{1,t}^2-e_{2,t}^2$，原假设为$\mathrm{E}[d_t]=0$，统计量为")
P.eq(r"\mathrm{DM}=\frac{\hat{\mu}_d}{\sqrt{\hat{V}/n}}")
P.eq(r"\hat{V}=\hat{\gamma}_0+2\sum_{k=1}^{4}\left(1-\frac{k}{5}\right)\hat{\gamma}_k")
P.eq(r"\hat{\gamma}_k=\frac{1}{n}\sum_{t=k+1}^{n}(d_t-\hat{\mu}_d)(d_{t-k}-\hat{\mu}_d)")
P.p(r"其中$\hat{\mu}_d$为$d_t$的样本均值，$\hat{\gamma}_k$为$d_t$的k阶样本自协方差，各阶统一以测试样本数n为分母。由于相邻样本的5日目标"
    r"相互重叠，长期方差$\hat{V}$采用4阶滞后的Newey-West估计，权重$1-k/5$为Bartlett核，可保证$\hat{V}$为正。"
    "再按Harvey等^{[25]}的方法作小样本修正：")
P.eq(r"\mathrm{DM}^{*}=c\,\mathrm{DM}")
P.eq(r"c^2=1+\frac{1-2h}{n}+\frac{h(h-1)}{n^2}")
P.p("式中c为修正因子，h＝5为预测步长，修正后的统计量用自由度n－1的t分布计算双侧p值。DM＜0表示模型1更准确。作为稳健性检查，改用DM原文"
    "不加权的截断方差估计重新计算，各项比较的显著性结论均不变。神经网络的每个配置用10个随机种子重复训练，表3、表4报告"
    "10个种子各自指标的均值；DM检验则先对10个种子的预测逐日取平均，再计算损失差。因此表3中LSTM的MSE（0.312）与DM检验所用"
    "平均预测的MSE（0.310）略有差别。")

# ---------------------------------------------------------------- 4 结果
P.h1("4　实验结果与分析")
P.h2("4.1　小波分解与去噪效果")
P.fig(f("图6_小波分解实例.png"), "2015年对数方差序列的db4三层小波分解", "Three-level db4 decomposition of log variance in 2015")
P.p("由图6可见，近似部分$A_3$清晰地勾勒出2015年6—7月和8—9月两次波动率高峰，细节部分$D_1$则主要是逐日的随机起伏。"
    "小波阈值去噪正是削弱$D_1$～$D_3$中的小系数、保留$A_3$的趋势。")
P.p("图7截取了2024年8月下旬至10月的3种序列。2024年9月24日起，政策密集出台，市场波动率骤然放大。全样本去噪序列从9月10日"
    "前后就开始持续上升：9月23日，原始值为－10.23，滚动去噪值为－9.97，而全样本去噪值已升至－8.71，相当于“提前”知道了第二天的"
    "剧烈波动。滚动去噪序列只在9月24日当天才随原始序列跳升。这一对比直观地说明了全样本去噪中的未来信息。在测试集上，3种输入"
    "与预测目标的相关系数分别为0.466（不去噪）、0.831（全样本去噪）和0.576（滚动去噪）。")
P.fig(f("图7_三种预处理序列对比.png"), "2024年9月前后3种预处理序列对比", "Three preprocessed series around September 2024")

P.h2("4.2　LSTM与基准模型的比较")
P.p("表3为不去噪输入下各模型在验证集和测试集上的表现。在测试集上，LSTM的MSE为0.312，比朴素模型（0.412）降低约24%，"
    "样本外R²为0.243，DM检验表明其显著优于朴素模型（DM^{*}＝－4.06，p＜0.001）。这说明波动率确实可以预测，LSTM从历史波动中"
    "学到了有用的规律。")
P.table("不去噪输入下各模型的预测表现", "Forecasting performance with raw input",
        [["数据集", "模型", "MSE", "$R^2_{\\mathrm{oos}}$", "QLIKE"],
         ["验证集", "朴素模型", "0.351", "0", "0.215"],
         ["", "HAR", "0.271", "0.229", "0.161"],
         ["", "BP", "0.266", "0.243", "0.156"],
         ["", "LSTM", "0.259", "0.263", "0.157"],
         ["测试集", "朴素模型", "0.412", "0", "0.246"],
         ["", "HAR", "0.313", "0.240", "0.195"],
         ["", "BP", "0.316", "0.234", "0.190"],
         ["", "LSTM", "0.312", "0.243", "0.193"]],
        [1.2, 1.6, 1.7, 1.7, 1.7],
        note="注：神经网络为10个随机种子的均值，MSE和QLIKE的标准差不超过0.005，R²的标准差最大为0.0084。")
P.p("但LSTM与HAR模型、BP网络之间没有显著差异。在验证集上LSTM的R²（0.263）略高于HAR（0.229），到测试集上二者几乎相同"
    "（0.243与0.240），DM检验的p值分别为0.57（对HAR）和0.30（对BP），均未达到5%的显著性水平。换言之，一个只有4个参数的线性模型，与有1.7万余个参数的"
    "LSTM预测能力相当。这与文献中“简单的波动率模型难以被超越”的结论一致^{[2,13]}：对日频波动率而言，日、周、月3个时间尺度的"
    "平均值已经概括了历史中绝大部分可预测的信息，LSTM的循环结构在此基础上能挖掘的额外信息很有限。HAR模型的估计系数为"
    r"$\beta_1$＝0.063、$\beta_2$＝0.387、$\beta_3$＝0.410，周、月尺度的权重远大于日尺度，也印证了波动率的长记忆特征。")

P.h2("4.3　小波预处理的影响")
P.p("表4和图8对比了3种预处理方案。结果非常一致：全样本去噪使HAR、BP、LSTM的样本外R²分别从0.240、0.234、0.243跃升到"
    "0.703、0.710、0.694，MSE降低约60%；而滚动去噪的R²为0.243、0.230、0.237，与不去噪几乎相同。")
P.table("3种预处理方案的测试集表现", "Test-set performance under three preprocessing schemes",
        [["模型", "预处理", "MSE", "$R^2_{\\mathrm{oos}}$", "QLIKE"],
         ["HAR", "不去噪", "0.313", "0.240", "0.195"],
         ["", "全样本去噪", "0.123", "0.703", "0.066"],
         ["", "滚动去噪", "0.312", "0.243", "0.195"],
         ["BP", "不去噪", "0.316", "0.234", "0.190"],
         ["", "全样本去噪", "0.119", "0.710", "0.064"],
         ["", "滚动去噪", "0.317", "0.230", "0.191"],
         ["LSTM", "不去噪", "0.312", "0.243", "0.193"],
         ["", "全样本去噪", "0.126", "0.694", "0.070"],
         ["", "滚动去噪", "0.314", "0.237", "0.199"]],
        [1.1, 1.85, 1.55, 1.55, 1.55],
        note="注：神经网络为10个随机种子的均值，R²的标准差在0.007～0.012之间。")
P.fig(f("图8_预处理对比柱状图.png"), "3种预处理方案下各模型的测试集样本外R²", "Out-of-sample R² on test set under three preprocessing schemes")
P.p("表5的DM检验进一步确认：对3个模型，全样本去噪都显著优于不去噪和滚动去噪（p＜0.0001）；在本测试期内，3个模型的滚动去噪与不去噪之间均未检出显著差异"
    "（p＝0.39～0.59）。图9给出了LSTM在测试集上的预测曲线。使用全样本去噪输入时，预测曲线几乎与真实值重合，连2024年10月初的"
    "波动率尖峰都“预测”得相当准确；而使用滚动去噪输入时，预测值在尖峰出现之后才跟上，这才是一个只依赖历史信息的模型应有的表现。")
P.table("Diebold-Mariano检验结果（测试集）", "Diebold-Mariano test results (test set)",
        [["比较内容（模型1对模型2）", "DM", "p值"],
         dm_row("LSTM对朴素模型", "LSTM 是否胜过朴素基准"),
         dm_row("LSTM对HAR", "LSTM 是否胜过 HAR"),
         dm_row("LSTM对BP", "LSTM 是否胜过 BP"),
         dm_row("HAR：全样本去噪对不去噪", "HAR：全样本去噪 vs 不去噪"),
         dm_row("HAR：滚动去噪对不去噪", "HAR：滚动去噪 vs 不去噪"),
         dm_row("BP：全样本去噪对不去噪", "BP：全样本去噪 vs 不去噪"),
         dm_row("BP：滚动去噪对不去噪", "BP：滚动去噪 vs 不去噪"),
         dm_row("LSTM：全样本去噪对不去噪", "LSTM：全样本去噪 vs 不去噪"),
         dm_row("LSTM：滚动去噪对不去噪", "LSTM：滚动去噪 vs 不去噪"),
         dm_row("LSTM：全样本去噪对滚动去噪", "LSTM：全样本去噪 vs 滚动去噪")],
        [4.6, 1.5, 1.5],
        note="注：DM为经HLN修正的统计量DM^{*}，DM＜0表示模型1更准确；前3行均为不去噪输入；神经网络取10个种子的平均预测。")
P.fig(f("图9_测试集预测.png"), "LSTM测试集预测：(a)滚动去噪；(b)全样本去噪", "LSTM forecasts on test set: (a) rolling denoising; (b) full-sample denoising")
P.p(r"全样本去噪的“痕迹”还体现在HAR模型的系数上：其估计系数变为$\beta_1$＝1.95、$\beta_2$＝－1.25、$\beta_3$＝0.27，"
    "日尺度权重异常放大且周尺度为负。这是因为去噪后的$x_t$已经混入了第t＋1日以后的信息，模型便把权重压在离未来最近的那个输入上，"
    "而不是在学习波动率本身的动态规律。")

P.h2("4.4　前视偏差剖析")
P.p("全样本去噪与滚动去噪有两处不同：前者使用了未来数据，且窗口长度（4495天）和由此计算的阈值也与后者（256天）不同。为了控制"
    r"后一因素，本文设计了剖析实验：固定窗口长度256天和阈值计算规则不变（窗口移动后参与计算的数据随之变化，阈值的数值也会相应改变），只让窗口向未来延伸k天，即用$(x_{t+k-255},\cdots,x_{t+k})$"
    "去噪并取其中对应第t天的值。k＝0即滚动去噪，k＝128时窗口以第t天为中心。为保证各k的样本一致，测试集截止于2026年5月18日"
    "（813个样本），每个神经网络配置用3个随机种子。")
P.fig(f("图10_前视偏差剖析.png"), "去噪窗口向未来延伸k天时的测试集样本外R²", "Out-of-sample R² when the denoising window extends k days into the future")
P.p("结果如图10所示。k＝0时，HAR、BP、LSTM的R²分别为0.246、0.229、0.232，与不去噪基本相同；只放开1天未来数据，R²就跃升至"
    "0.443、0.435、0.451，几乎翻倍；k＝3时LSTM达到0.736。由于预测目标恰好覆盖未来5天，k≥5后窗口已经“看到”了目标的全部数据，"
    "此后R²不再单调变化，其起伏来自小波边界效应。k＝64与k＝128的结果几乎完全相同（HAR均为0.724），与2.2.4节推算的约±49天"
    "影响范围相吻合。可见，在窗口长度和阈值计算规则相同的条件下，仅引入1个交易日的未来数据，LSTM的样本外R²就由0.232升至0.451，"
    "表明前视信息是全样本去噪精度虚高的主要来源。")

# ---------------------------------------------------------------- 5 讨论
P.h1("5　讨论")
P.p("**（1）为什么滚动去噪没有带来提升？**滚动去噪的输出是窗口最后一个点，正处于小波变换的边界上。边界处只能用对称延拓"
    "代替缺失的未来数据，去噪效果被大大削弱，去噪序列与原始序列的相关系数高达0.894。更根本的原因在于，日频波动率中的“噪声”"
    "与“信号”并不像工程信号那样有清晰的频带分界：明天的波动率冲击在今天看来就是不可预测的噪声。去噪只能对已有信息做平滑，"
    "而HAR模型的周、月平均本身就是一种平滑，LSTM也能自行学习类似的滤波，因此额外的因果去噪很难再提供新信息。")
P.p("**（2）对相关研究的启示。**以本文数据为例，一篇采用全样本去噪的论文会报告“小波去噪使LSTM的R²从0.24提高到0.69”，"
    "并得出“小波去噪显著提升预测精度”的结论，而这一结论在实际预测中完全无法兑现。凡是在切分样本之前对整段数据做的处理，"
    "包括小波去噪、经验模态分解、标准化和缺失值插补，都应检查是否使用了未来数据。检验方法也很简单：把处理改为滚动方式，"
    "看精度是否保持。")
P.p("**（3）与土木工程的联系。**在结构健康监测中，离线的损伤诊断可以对整段记录做双边滤波；但若要做在线预警，例如根据实测"
    "加速度预测下一时段的结构响应，就会遇到与本文完全相同的问题：预警时刻之后的数据不可能参与当前的滤波。本文的剖析方法"
    "可以直接用来检验这类工程预测模型是否存在“偷看未来”。")
P.p("**（4）局限。**本文只研究了一个指数和一种样本划分，测试期为2023—2026年，结论能否推广到个股、其他市场和其他时期有待"
    "检验；只对输入去噪，若连预测目标也一并做全样本去噪（文献中也很常见），虚高程度可能更严重；神经网络的超参数只搜索了隐藏"
    "单元数，更精细的调参（例如用遗传算法搜索）或加入成交量等更多特征，可能使LSTM相对HAR的表现有所改变。")

# ---------------------------------------------------------------- 6 结论
P.h1("6　结论")
P.p("本文以沪深300指数为对象，用LSTM神经网络预测未来5个交易日平均方差的对数，并系统检验了小波去噪预处理中的前视偏差，得到以下结论：")
P.p("（1）波动率具有显著的聚集特征，可以预测。LSTM在2023—2026年样本外测试中，对数方差尺度上的均方误差比朴素模型降低约24%，差异显著。")
P.p("（2）LSTM与HAR线性模型、BP神经网络的预测精度无显著差异。对日频波动率预测，复杂的循环结构并未带来额外收益，"
    "HAR这样简洁的基准模型不可或缺。")
P.p("（3）全样本小波去噪使3种模型的样本外R²由约0.24虚增至约0.70，而只用历史数据的滚动去噪没有显著提升；去噪窗口仅向未来"
    "延伸1天，R²就由0.23升至0.45。全样本去噪的精度提升主要来自前视偏差。")
P.p("（4）用于预测的数据预处理必须满足因果性，即第t天的处理结果只能依赖第t天及以前的数据。评价“小波去噪＋神经网络”类方法时，"
    "应采用滚动去噪并辅以显著性检验。")
P.p("本文全部代码与数据已整理为可一键复现的程序包，随论文电子版提交。")

# ---------------------------------------------------------------- 参考文献
P.ref_title()
refs = [
    "POON S H, GRANGER C W J. Forecasting volatility in financial markets: a review[J]. Journal of Economic Literature, 2003, 41(2): 478-539.",
    "ANDERSEN T G, BOLLERSLEV T. Answering the skeptics: yes, standard volatility models do provide accurate forecasts[J]. International Economic Review, 1998, 39(4): 885-905.",
    "ENGLE R F. Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation[J]. Econometrica, 1982, 50(4): 987-1007.",
    "BOLLERSLEV T. Generalized autoregressive conditional heteroskedasticity[J]. Journal of Econometrics, 1986, 31(3): 307-327.",
    "HOU Z, NOORI M, AMAND R S. Wavelet-based approach for structural damage detection[J]. Journal of Engineering Mechanics, 2000, 126(7): 677-683.",
    "BAO W, YUE J, RAO Y. A deep learning framework for financial time series using stacked autoencoders and long-short term memory[J]. PLoS ONE, 2017, 12(7): e0180944.",
    "KIM H Y, WON C H. Forecasting the volatility of stock price index: a hybrid model integrating LSTM with multiple GARCH-type models[J]. Expert Systems with Applications, 2018, 103: 25-37.",
    "LÓPEZ DE PRADO M. Advances in financial machine learning[M]. Hoboken: Wiley, 2018.",
    "CONT R. Empirical properties of asset returns: stylized facts and statistical issues[J]. Quantitative Finance, 2001, 1(2): 223-236.",
    "ZHOU X. A practical guide to quantitative finance interviews[M]. [S.l.]: [s.n.], 2008.",
    "PARKINSON M. The extreme value method for estimating the variance of the rate of return[J]. Journal of Business, 1980, 53(1): 61-65.",
    "CORSI F. A simple approximate long-memory model of realized volatility[J]. Journal of Financial Econometrics, 2009, 7(2): 174-196.",
    "PATTON A J, SHEPPARD K. Good volatility, bad volatility: signed jumps and the persistence of volatility[J]. Review of Economics and Statistics, 2015, 97(3): 683-697.",
    "DAUBECHIES I. The wavelet transform, time-frequency localization and signal analysis[J]. IEEE Transactions on Information Theory, 1990, 36(5): 961-1005.",
    "MALLAT S G. A theory for multiresolution signal decomposition: the wavelet representation[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 1989, 11(7): 674-693.",
    "DAUBECHIES I. Ten lectures on wavelets[M]. Philadelphia: SIAM, 1992.",
    "DONOHO D L, JOHNSTONE I M. Ideal spatial adaptation by wavelet shrinkage[J]. Biometrika, 1994, 81(3): 425-455.",
    "DONOHO D L. De-noising by soft-thresholding[J]. IEEE Transactions on Information Theory, 1995, 41(3): 613-627.",
    "PERCIVAL D B, WALDEN A T. Wavelet methods for time series analysis[M]. Cambridge: Cambridge University Press, 2000.",
    "RUMELHART D E, HINTON G E, WILLIAMS R J. Learning representations by back-propagating errors[J]. Nature, 1986, 323(6088): 533-536.",
    "HOCHREITER S, SCHMIDHUBER J. Long short-term memory[J]. Neural Computation, 1997, 9(8): 1735-1780.",
    "KINGMA D P, BA J. Adam: a method for stochastic optimization[C]//Proceedings of the 3rd International Conference on Learning Representations. San Diego: ICLR, 2015.",
    "PATTON A J. Volatility forecast comparison using imperfect volatility proxies[J]. Journal of Econometrics, 2011, 160(1): 246-256.",
    "DIEBOLD F X, MARIANO R S. Comparing predictive accuracy[J]. Journal of Business & Economic Statistics, 1995, 13(3): 253-263.",
    "HARVEY D, LEYBOURNE S, NEWBOLD P. Testing the equality of prediction mean squared errors[J]. International Journal of Forecasting, 1997, 13(2): 281-291.",
]
for i, r in enumerate(refs, 1):
    P.ref(i, r)

# =====================================================================
# 三、英文题目 → 英文关键词（单栏）
# =====================================================================
P.new_section(1)
P.line("Volatility Forecasting of the CSI 300 Index Based on LSTM Neural Network: "
       "On Look-ahead Bias in Wavelet Denoising Preprocessing", size="三号", bold=True, after=10.5)
P.line("××× ×××　×××", size="五号", italic=True)
P.line("(School of Civil Engineering and Transportation, South China University of Technology, Guangzhou 510640, Guangdong, China)",
       size="小五", after=10.5)
P.labeled("Abstract: ",
          "Long short-term memory (LSTM) networks are widely used to forecast financial volatility, but their advantage over simple "
          "benchmarks and the high accuracy reported by wavelet-denoising-plus-neural-network studies need strict out-of-sample tests. "
          "Using daily CSI 300 index data from 2010 to 2026, this paper measures daily variance with the Parkinson range estimator and "
          "trains an LSTM network to forecast the logarithm of the average variance over the next five trading days, with a naive "
          "model, the HAR model and a BP network as benchmarks. Three input schemes are compared: no denoising, full-sample wavelet "
          "denoising, and rolling wavelet denoising that uses past data only. In the test period from January 2023 to November 2026, "
          "the LSTM reduces the mean squared error on the log-variance scale by about 24% relative to the naive model "
          "(Diebold-Mariano test, p<0.001), but is not significantly better than HAR or BP. Full-sample denoising inflates the "
          "out-of-sample R² of all three models from about 0.24 to about 0.70, whereas rolling denoising brings no significant gain. "
          "With the window length and threshold rule fixed, letting the denoising window see only one future trading day raises the "
          "R² of the LSTM from 0.23 to 0.45. Look-ahead bias is thus the main source of the accuracy gain from full-sample denoising, "
          "and preprocessing for forecasting must be causal.",
          label_font=(TNR, TNR), text_font=(TNR, TNR))
P.labeled("Key words: ", "long short-term memory network; volatility forecasting; wavelet threshold denoising; look-ahead bias; CSI 300 index",
          label_font=(TNR, TNR), text_font=(TNR, TNR))

P.save(OUT)
print("已生成", OUT)
