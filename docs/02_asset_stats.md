# asset_stats.py — 逐行代码说明

> **功能定位**：项目第二阶段（通用统计部分）。读取 `returns.csv`，计算 6 种资产的年化统计指标，输出汇总表格、相关性热力图、累计收益曲线三张 PNG 图及两个 CSV。

---

## 1. 模块导入

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
```

| 库 | 用途 |
|----|------|
| `pandas` | 读取 CSV、DataFrame 操作 |
| `numpy` | 数值计算（标准差、开方、矩阵操作） |
| `matplotlib.pyplot` | 底层绘图引擎，控制图形、坐标轴、保存 |
| `matplotlib.ticker` | 控制坐标轴刻度格式，此处用 `FormatStrFormatter` 把 y 轴格式化为 `$XX` |
| `seaborn` | 基于 matplotlib 的统计可视化库，`sns.heatmap()` 一行画出带颜色编码的相关矩阵 |
| `pathlib.Path` | 路径操作（同 download_data.py） |

---

## 2. 常量定义

```python
DATA_DIR = Path(__file__).parent.parent / "data"
OUT_DIR  = Path(__file__).parent.parent / "data"
```

两个路径常量指向同一目录 `bitcoin_portfolio/data/`。分开定义是为了语义区分：`DATA_DIR` 是输入来源，`OUT_DIR` 是输出目标。若未来改变输出位置，只修改 `OUT_DIR` 即可。

```python
ANNUAL_DAYS = {"BTC-USD": 365, "default": 252}
RISK_FREE_RATE = 0.05
```

| 常量 | 说明 |
|------|------|
| `ANNUAL_DAYS` | 年化基数字典。BTC 全年无休 → 365；股票/ETF 约 252 个交易日 → 252 |
| `RISK_FREE_RATE = 0.05` | 无风险利率设为 5%，近似 2024–2026 年美联储联邦基金利率水平（美国 3 个月国债收益率）。夏普比率计算需要减去无风险利率 |

```python
ASSET_LABELS = {
    "SPY": "US Equity (SPY)",
    "GLD": "Gold (GLD)",
    ...
}
```

ticker → 可读名称的映射字典，用于图表标签和表格行名，避免图上出现晦涩代码。

---

## 3. `load_returns()` — 读取收益率数据

```python
def load_returns() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "returns.csv", index_col=0, parse_dates=True)
```

| 参数 | 说明 |
|------|------|
| `index_col=0` | 将第一列（日期列）设为 DataFrame 的行索引，否则日期会作为普通列 |
| `parse_dates=True` | 自动将索引解析为 `DatetimeIndex`（而不是字符串），使后续 `.loc["2017":]` 等时间切片操作生效 |

---

## 4. `annualisation_factor()` — 获取年化基数

```python
def annualisation_factor(ticker: str) -> int:
    return ANNUAL_DAYS.get(ticker, ANNUAL_DAYS["default"])
```

`dict.get(key, default)` 的用法：如果 `ticker` 是 `"BTC-USD"` 返回 365，否则返回 252（`"default"` 键对应的值）。函数很简单，但将这个查询逻辑封装起来，避免在 `compute_stats` 内散落多处 if/else。

---

## 5. `compute_stats()` — 计算核心统计指标

```python
def compute_stats(returns: pd.DataFrame) -> pd.DataFrame:
    records = []
    for col in returns.columns:
        s = returns[col].dropna()           # 行 A
        n = annualisation_factor(col)       # 行 B
        ann_ret = s.mean() * n              # 行 C
        ann_vol = s.std() * np.sqrt(n)      # 行 D
        sharpe  = (ann_ret - RISK_FREE_RATE) / ann_vol  # 行 E

        cum     = (1 + s).cumprod()         # 行 F
        roll_max = cum.cummax()             # 行 G
        dd      = (cum - roll_max) / roll_max  # 行 H
        max_dd  = dd.min()                  # 行 I

        records.append({...})
    df = pd.DataFrame(records).set_index("Asset")
    return df
```

### 逐行详解

**行 A** — `s = returns[col].dropna()`  
去掉 NaN 值再计算，对 BTC 而言会跳过 2010–2014 年的缺失行，确保统计基于真实数据。

**行 B** — `n = annualisation_factor(col)`  
BTC 返回 365，其余返回 252。

**行 C** — `ann_ret = s.mean() * n`  
年化收益率的近似计算：
```
日均收益（算术平均）× 年化天数 ≈ 年化收益率
```
这是**算术平均**年化，与几何平均（复利）不同。算术平均偏高，但在 Markowitz 均值-方差框架中是标准做法（均值-方差模型假设收益率正态分布，算术均值是其期望的无偏估计）。

**行 D** — `ann_vol = s.std() * np.sqrt(n)`  
年化波动率：
```
日收益标准差 × √年化天数 = 年化波动率
```
这来自随机游走假设：若日收益率独立同分布，则 n 天的方差 = n × 日方差，标准差 = √n × 日标准差。

**行 E** — `sharpe = (ann_ret - RISK_FREE_RATE) / ann_vol`  
**夏普比率（Sharpe Ratio）**：
```
Sharpe = (年化收益 - 无风险利率) / 年化波动率
```
衡量每承担一单位风险获得的超额收益。夏普 > 1 通常被认为优秀，> 2 非常优秀。

**行 F** — `cum = (1 + s).cumprod()`  
计算累计净值：
```
NAV_t = Π(1 + r_i)  从 i=1 到 t
```
`cumprod()` 是累积乘积。从 $1 开始，每日乘以 `(1 + 日收益率)`，得到资产增长曲线。

**行 G** — `roll_max = cum.cummax()`  
`cummax()` 返回**截至每一天的历史最高净值**：
```
peak_t = max(NAV_1, NAV_2, ..., NAV_t)
```

**行 H** — `dd = (cum - roll_max) / roll_max`  
**逐日回撤**（Drawdown）：
```
DD_t = (NAV_t - peak_t) / peak_t
```
始终 ≤ 0（净值不高于历史峰值时为负，正好等于峰值时为 0）。

**行 I** — `max_dd = dd.min()`  
取回撤序列的最小值（最负的值）= **最大回撤（Maximum Drawdown）**。例如 BTC 的 -0.834 表示历史上最大曾从峰值跌去 83.4%。

---

## 6. `plot_stats_table()` — 绘制统计指标表格图

```python
def plot_stats_table(stats: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 3.5))   # 行 A
    ax.axis("off")                               # 行 B
    display = stats[...].copy()                  # 行 C
    display["Ann. Return"]     = display["Ann. Return"].map("{:.1%}".format)    # 行 D
    display["Ann. Volatility"] = display["Ann. Volatility"].map("{:.1%}".format)
    display["Sharpe Ratio"]    = display["Sharpe Ratio"].map("{:.2f}".format)
    display["Max Drawdown"]    = display["Max Drawdown"].map("{:.1%}".format)
    tbl = ax.table(                              # 行 E
        cellText=display.values,
        rowLabels=display.index,
        colLabels=display.columns,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)  # 行 F
    tbl.set_fontsize(10)           # 行 G
    tbl.scale(1, 1.6)              # 行 H
```

| 标记 | 说明 |
|------|------|
| 行 A | 创建 11英寸×3.5英寸的画布，`fig` 是整张图，`ax` 是其中的坐标轴对象 |
| 行 B | `ax.axis("off")` 关闭坐标轴的刻度线和边框，因为表格不需要坐标轴 |
| 行 C | `.copy()` 创建副本，避免后续格式化操作修改原始 `stats` DataFrame |
| 行 D | `Series.map("{:.1%}".format)` 将浮点数映射为百分比字符串：`0.666` → `"66.6%"`；`{:.2f}` 保留两位小数 |
| 行 E | `ax.table()` 在坐标轴上绘制表格，`cellText` 是单元格内容（2D列表），`rowLabels`/`colLabels` 是行列标题 |
| 行 F | 关闭自动字体大小调整（否则会根据表格大小自动缩小字体） |
| 行 G | 固定字体为 10pt |
| 行 H | `tbl.scale(1, 1.6)`：水平缩放因子 1（不变），垂直缩放因子 1.6（增大行高，使表格不那么拥挤） |

---

## 7. `plot_correlation()` — 绘制相关性热力图

```python
def plot_correlation(returns: pd.DataFrame):
    corr = returns.dropna().rename(columns=ASSET_LABELS).corr()   # 行 A
    fig, ax = plt.subplots(figsize=(7, 5.5))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)           # 行 B（未使用）
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdYlGn",               # 行 C
        vmin=-1, vmax=1, linewidths=0.5, ax=ax,
        annot_kws={"size": 9},
    )
```

| 标记 | 说明 |
|------|------|
| 行 A | `returns.dropna()` 只保留所有资产都有数据的日期（即 BTC 上线后的公共区间 2014 年后）；`.corr()` 计算 Pearson 相关系数矩阵（6×6） |
| 行 B | `np.triu()` 生成上三角布尔矩阵，`k=1` 表示不含对角线。原意是用 `mask` 遮住上三角只显示下三角，但代码中实际未将 `mask` 传给 `sns.heatmap()`，所以最终显示完整矩阵 |
| 行 C | seaborn 热力图参数：`annot=True` 在每格显示数值；`fmt=".2f"` 格式化为两位小数；`cmap="RdYlGn"` 红-黄-绿色阶（负相关红色，正相关绿色）；`vmin/vmax` 固定色阶范围为 [-1, 1] |

---

## 8. `plot_cumulative_returns()` — 绘制累计收益曲线

```python
def plot_cumulative_returns(returns: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 5))
    for col in returns.columns:
        s   = returns[col].dropna()           # 行 A
        cum = (1 + s).cumprod()               # 行 B
        ax.plot(cum.index, cum.values, ...)   # 行 C
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.0f"))  # 行 D
```

| 标记 | 说明 |
|------|------|
| 行 A | `dropna()` 让每个资产从**自己有数据的第一天**开始，而不是强制统一起点。BTC 从 2014 年起步，SPY 从 2010 年起步，各自以 $1 为基准 |
| 行 B | 累计净值，同 `compute_stats` 中的计算 |
| 行 C | `cum.index` 是日期序列，`cum.values` 是对应净值，`ax.plot()` 画折线 |
| 行 D | `FormatStrFormatter("$%.0f")` 将 y 轴刻度格式化为 `$1`, `$50`, `$100` 等带美元符号的整数 |

---

## 9. `main()` — 主流程

```python
def main():
    returns = load_returns()               # 读取收益率

    stats = compute_stats(returns)
    stats.to_csv(OUT_DIR / "stats_summary.csv")     # 保存统计指标 CSV

    corr = returns.dropna().corr()
    corr.to_csv(OUT_DIR / "correlation_matrix.csv") # 保存相关矩阵 CSV

    plot_stats_table(stats)          # 生成 stats_table.png
    plot_correlation(returns)        # 生成 correlation_heatmap.png
    plot_cumulative_returns(returns) # 生成 cumulative_returns.png
```

注意 `main()` 里独立计算了一次 `corr`（用于存 CSV），而 `plot_correlation()` 内部也计算了一次 `corr`（用于画图）。两次计算结果相同，是轻微重复，但保持了各函数的独立性。

---

## 10. 输出文件

| 文件 | 说明 |
|------|------|
| `data/stats_summary.csv` | 各资产年化收益、波动率、夏普、最大回撤等指标表 |
| `data/correlation_matrix.csv` | 6×6 Pearson 相关矩阵（公共日期区间） |
| `data/stats_table.png` | 统计指标表格图（用于报告） |
| `data/correlation_heatmap.png` | 相关性热力图 |
| `data/cumulative_returns.png` | 累计收益曲线（各资产以各自起点 $1 开始） |

---

*前置依赖：必须先运行 `download_data.py` 生成 `returns.csv`。*
