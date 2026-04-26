# bitcoin_analysis.py — 逐行代码说明

> **功能定位**：项目第二阶段（BTC 专项分析）。与 `asset_stats.py` 并列，专门研究比特币的市场行为特征：对标普 500 的 Beta 系数（分 2017 年前后两段）和 1 年滚动统计指标。这是全项目最关键的实证发现来源。

---

## 1. 模块导入

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats as scipy_stats
from pathlib import Path
```

| 库 | 用途 |
|----|------|
| `pandas`, `numpy`, `matplotlib.pyplot` | 同前（数据操作、数值计算、绘图） |
| `matplotlib.dates as mdates` | 专门处理坐标轴日期格式，`mdates.DateFormatter("%Y")` 将 x 轴刻度显示为年份 |
| `scipy.stats as scipy_stats` | SciPy 统计子模块，此处用 `scipy_stats.linregress()` 进行线性回归，计算 Beta 和 R² |

---

## 2. 常量定义

```python
RISK_FREE_RATE   = 0.05
BTC_ANNUAL_DAYS  = 365
EQUITY_ANNUAL_DAYS = 252

SPLIT_DATE     = "2017-01-01"
ROLLING_WINDOW = 365
```

| 常量 | 说明 |
|------|------|
| `SPLIT_DATE = "2017-01-01"` | 分析的**核心分割点**。2017 年是比特币进入主流视野的转折年，同年 BTC 价格从约 $1000 涨至近 $20000，大量机构和散户入场，市场结构发生根本改变。选 2017 年作为切割点有充分的学术和市场依据 |
| `ROLLING_WINDOW = 365` | 滚动窗口大小：365 个日历日（不是 252 个交易日）。BTC 全年交易，用日历天数窗口可以确保窗口内天数一致 |

---

## 3. `compute_beta()` — 单次 Beta 回归

```python
def compute_beta(btc: pd.Series, spy: pd.Series) -> dict:
    common = btc.dropna().index.intersection(spy.dropna().index)  # 行 A
    b = btc.loc[common]
    s = spy.loc[common]
    slope, intercept, r, p, se = scipy_stats.linregress(s.values, b.values)  # 行 B
    return {"beta": slope, "alpha_daily": intercept, "r_squared": r**2, "n": len(common)}
```

### 逐行详解

**行 A** — 取公共有效日期：
```python
common = btc.dropna().index.intersection(spy.dropna().index)
```
- `btc.dropna().index`：BTC 有实际价格数据的日期集合
- `spy.dropna().index`：SPY 有数据的日期集合（SPY 是工作日，BTC 是每天）
- `.intersection()`：取**交集**，只保留两者都有数据的日期

这是必要的对齐操作：SPY 周末不交易，BTC 周末有数据，直接用原始序列做回归会因日期不对齐产生错误。

**行 B** — `scipy_stats.linregress(x, y)` 是 OLS 线性回归：
```
BTC_return = α + β × SPY_return + ε
```
函数返回 5 个值：

| 返回值 | 变量名 | 含义 |
|--------|--------|------|
| `slope` | β（Beta） | BTC 对 SPY 的敏感度：SPY 涨 1%，BTC 平均涨 β% |
| `intercept` | α（Alpha） | 日 Alpha：在控制市场风险后 BTC 每日的超额收益 |
| `r` | 相关系数 r | Pearson 相关系数，`r**2` = R² 决定系数（解释方差比例） |
| `p` | p 值 | 回归系数的显著性，此处未使用但被接收 |
| `se` | 标准误 | 斜率的标准误差，此处未使用 |

> **Beta 的经济含义**：
> - β = 0：完全独立于市场
> - β = 1：与市场同步波动
> - β = 2：市场涨/跌 1%，资产涨/跌 2%（高杠杆暴露）
> - β < 0：与市场反向运动（对冲资产）

---

## 4. `beta_by_period()` — 分期 Beta 分析

```python
def beta_by_period(returns: pd.DataFrame) -> pd.DataFrame:
    btc = returns["BTC-USD"]
    spy = returns["SPY"]
    split = pd.Timestamp(SPLIT_DATE)                    # 行 A

    periods = {
        "Pre-2017 (2014–2016)": (None, split),          # 行 B
        "Post-2017 (2017–2026)": (split, None),
        "Full History":          (None, None),
    }
    rows = []
    for label, (start, end) in periods.items():
        b = btc.loc[start:end] if start or end else btc  # 行 C
        s = spy.loc[start:end] if start or end else spy
        res = compute_beta(b, s)
        rows.append({"Period": label, **res})            # 行 D
    df = pd.DataFrame(rows).set_index("Period")
    return df
```

| 标记 | 说明 |
|------|------|
| 行 A | 将字符串 `"2017-01-01"` 转为 `pd.Timestamp` 对象，使其可用于 `.loc[]` 切片 |
| 行 B | 用 `(start, end)` 元组定义每个时期：`None` 表示不限制该端，`split` 表示截止到 2017 年初 |
| 行 C | `btc.loc[start:end]`：pandas 的 DatetimeIndex 切片，包含两端。`if start or end` 判断是否需要切片（"Full History" 两端都是 None，直接用原始序列） |
| 行 D | `**res` 是字典解包：将 `{"beta": x, "alpha_daily": y, ...}` 展开合并到当前字典中，等价于把多个键值对一次性加入 |

---

## 5. `rolling_btc_stats()` — 滚动统计计算

这是本脚本最复杂、最耗时的函数。

```python
def rolling_btc_stats(returns: pd.DataFrame) -> pd.DataFrame:
    btc = returns["BTC-USD"].dropna()
    rf_daily = RISK_FREE_RATE / BTC_ANNUAL_DAYS         # 行 A

    roll_ret    = btc.rolling(ROLLING_WINDOW).mean() * BTC_ANNUAL_DAYS  # 行 B
    roll_vol    = btc.rolling(ROLLING_WINDOW).std()  * np.sqrt(BTC_ANNUAL_DAYS)  # 行 C
    roll_sharpe = (roll_ret - RISK_FREE_RATE) / roll_vol                 # 行 D
```

| 标记 | 说明 |
|------|------|
| 行 A | 将年化无风险利率转换为日频（当前代码中未实际使用此变量，计算 roll_sharpe 时直接用年化 `RISK_FREE_RATE`） |
| 行 B | `btc.rolling(365)` 创建滚动窗口对象，`.mean()` 取窗口内日均收益，乘以 365 得年化收益率。前 364 天因窗口未满，结果为 NaN |
| 行 C | 滚动年化波动率：窗口内日收益标准差 × √365 |
| 行 D | 滚动夏普：`(年化收益 - 5%) / 年化波动率`，全部是已年化的值，可以直接相减再除 |

```python
    # Rolling beta vs SPY
    spy = returns["SPY"]
    common = btc.index.intersection(spy.dropna().index)  # 行 E
    btc_c = btc.loc[common]
    spy_c = spy.loc[common]

    roll_beta = pd.Series(index=common, dtype=float)     # 行 F
    for i in range(ROLLING_WINDOW, len(common)):         # 行 G
        b_w = btc_c.iloc[i - ROLLING_WINDOW:i]          # 行 H
        s_w = spy_c.iloc[i - ROLLING_WINDOW:i]          # 行 I
        slope, *_ = scipy_stats.linregress(s_w.values, b_w.values)  # 行 J
        roll_beta.iloc[i] = slope                        # 行 K
```

| 标记 | 说明 |
|------|------|
| 行 E | 对齐 BTC 和 SPY 的公共交易日（SPY 无周末数据，必须对齐） |
| 行 F | 预分配一个与 `common` 索引对齐的空 Series，后续逐个填入 Beta 值 |
| 行 G | 从第 365 个数据点开始循环（前 364 个点窗口未满，跳过）。循环次数约 2800 次，是性能瓶颈 |
| 行 H/I | `iloc[i - 365 : i]`：取当前点往前 365 个交易日的窗口数据（位置索引切片） |
| 行 J | 对该窗口执行线性回归，`*_` 是 Python 解包语法，将除 `slope` 外的 4 个返回值丢弃 |
| 行 K | 将当前时点的 Beta 值存入结果 Series |

> **为什么滚动 Beta 要用循环而不是 `.rolling().apply()`？**  
> `linregress` 需要同时操作两个序列（BTC 和 SPY），而 pandas 的 `.rolling().apply()` 每次只能传入单列数据。处理双变量滚动回归必须手动循环，这是常见的 pandas 局限。

```python
    df = pd.DataFrame({
        "Rolling Ann. Return":     roll_ret,
        "Rolling Ann. Volatility": roll_vol,
        "Rolling Sharpe":          roll_sharpe,
        "Rolling Beta vs SPY":     roll_beta,
    }).dropna(how="all")
    return df
```

将四个 Series 合并为 DataFrame，`.dropna(how="all")` 删除四列均为 NaN 的早期行（即窗口未满的前 364 天）。

---

## 6. `plot_beta_periods()` — Beta 分期表格图

```python
def plot_beta_periods(beta_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis("off")
    display = beta_df.copy()
    display["beta"]        = display["beta"].map("{:.3f}".format)     # 3位小数
    display["alpha_daily"] = display["alpha_daily"].map("{:.5f}".format)  # 5位小数（日alpha很小）
    display["r_squared"]   = display["r_squared"].map("{:.3f}".format)
    display["n"]           = display["n"].astype(str)
    tbl = ax.table(
        cellText=display.values,
        rowLabels=display.index,
        colLabels=["Beta", "Daily Alpha", "R²", "N Days"],
        ...
    )
```

日 Alpha 用 5 位小数是因为其数值极小（如 0.00123），若只用 2 位小数会显示为 0.00，无法区分正负。

---

## 7. `plot_rolling_stats()` — 滚动统计三联图

```python
def plot_rolling_stats(roll: pd.DataFrame):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)  # 行 A
```

`plt.subplots(3, 1)` 创建 3 行 1 列的子图布局，返回包含 3 个坐标轴的数组 `axes`。`sharex=True` 使三个子图共享同一 x 轴（日期轴），拖动/缩放时同步。

```python
    axes[0].plot(roll.index, roll["Rolling Ann. Return"] * 100, color="#2196F3", ...)
    axes[0].axhline(0, color="black", linewidth=0.5, linestyle="--")   # 行 B
```

**行 B** — `axhline(0)` 在 y=0 处画一条水平参考线，帮助读者识别 BTC 年化收益为负的时期（熊市）。

```python
    axes[2].axhline(1, ...)                                             # 行 C
    axes[2].axvline(pd.Timestamp(SPLIT_DATE), color="red", ...)        # 行 D
```

| 标记 | 说明 |
|------|------|
| 行 C | Beta=1 的水平参考线，表示与市场完全同步的基准 |
| 行 D | 2017-01-01 的垂直分割线（红色虚线），对应 `SPLIT_DATE`，直观显示 Beta 在 2017 年后的变化趋势 |

```python
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
```

设置 x 轴刻度格式为 4 位年份（`%Y`），替换默认的日期时间格式，使图表更简洁。

---

## 8. `main()` — 主流程

```python
def main():
    returns = load_returns()

    beta_df = beta_by_period(returns)
    beta_df.to_csv(OUT_DIR / "btc_beta.csv")          # 分期 Beta 结果

    roll = rolling_btc_stats(returns)                  # 约耗时 10 秒
    roll.to_csv(OUT_DIR / "btc_rolling_stats.csv")     # 约 340,000 字节

    plot_beta_periods(beta_df)    # → btc_beta_table.png
    plot_rolling_stats(roll)      # → btc_rolling_stats.png
```

---

## 9. 输出文件

| 文件 | 说明 |
|------|------|
| `data/btc_beta.csv` | 3 行表格：Pre-2017 / Post-2017 / Full，含 Beta、Alpha、R²、样本量 |
| `data/btc_rolling_stats.csv` | 约 2800 行，含每日滚动年化收益/波动/夏普/Beta（每行一个日期） |
| `data/btc_beta_table.png` | 分期 Beta 对比表图 |
| `data/btc_rolling_stats.png` | 三联时序图（收益/波动/Beta，带 2017 分割线） |

---

## 10. 核心发现总结

通过此脚本得出的关键数字（将在 `walk_forward.py` 中作为策略设计依据）：

| 指标 | Pre-2017 | Post-2017 |
|------|---------|-----------|
| Beta vs SPY | ≈ -0.08 | ≈ 0.94 |
| R² | ≈ 0.001 | ≈ 0.28 |
| 含义 | 真正的分散化资产 | 与美股高度相关 |

---

*前置依赖：必须先运行 `download_data.py` 生成 `returns.csv`。*
