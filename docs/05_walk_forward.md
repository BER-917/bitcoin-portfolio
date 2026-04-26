# walk_forward.py — 逐行代码说明

> **功能定位**：项目第三阶段 b（样本外验证），是整个项目最核心的脚本。实现 Walk-Forward 滚动回测引擎：每年用前 3 年历史数据优化权重，然后持有下一年，全程不接触未来数据。集成了 Ledoit-Wolf 协方差收缩（学术改进）和 BTC 权重上限约束，是给出最终投资建议的依据。

---

## 1. 模块导入

```python
from __future__ import annotations
import pandas as pd
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from typing import Optional
from sklearn.covariance import LedoitWolf
```

新增导入（相比 `optimization.py`）：

| 库 | 用途 |
|----|------|
| `sklearn.covariance.LedoitWolf` | scikit-learn 中 Ledoit-Wolf 收缩估计器，拟合历史收益后返回收缩后的协方差矩阵 |

---

## 2. 关键常量

```python
RISK_FREE_RATE  = 0.05
BTC_ANNUAL_DAYS = 365
EQ_ANNUAL_DAYS  = 252
TRAIN_YEARS     = 3     # 训练窗口：3 年
REBAL_MONTHS    = 12    # 再平衡频率：每 12 个月
VOL_LIMIT       = 0.12  # 波动率约束：12%
BTC_CAP         = 0.10  # BTC 权重上限：10%
```

| 常量 | 设计依据 |
|------|---------|
| `TRAIN_YEARS = 3` | 3 年 ≈ 750 个交易日，足以估计相关性，但不会过于依赖远古数据（市场结构变化后的早期数据反而有害） |
| `REBAL_MONTHS = 12` | 每年再平衡一次，平衡交易成本和及时响应市场变化。更频繁再平衡（如月度）会显著增加 BTC 高交易成本的影响 |
| `BTC_CAP = 0.10` | Briere et al. (2015) 建议 1–5%，此处取 10% 作为较宽松的上界，给 BTC 充分的发挥空间同时控制极端风险 |

```python
COLORS = {
    "Max Sharpe (w/ BTC)":   "#1565C0",
    "LW Sharpe + BTC ≤10%":  "#00ACC1",   # 推荐策略（青色）
    "Max Sharpe (w/o BTC)":  "#C62828",
    "Vol ≤ 12% (w/ BTC)":    "#2E7D32",
    "Equal Weight":           "#F57F17",
    "60/40 SPY/TLT":          "#6A1B9A",
}
```

为每条净值曲线预先指定颜色，避免 matplotlib 自动配色导致颜色混乱。推荐策略"LW Sharpe + BTC ≤10%"用青色（`#00ACC1`）以在图中突出显示。

---

## 3. `_ann_factors()` — 年化因子向量

```python
def _ann_factors(tickers: list[str]) -> np.ndarray:
    return np.array([BTC_ANNUAL_DAYS if t == "BTC-USD" else EQ_ANNUAL_DAYS
                     for t in tickers])
```

与 `optimization.py` 中的逻辑相同，提取为独立函数避免代码重复（此脚本是自包含的，不导入 `optimization.py`）。

---

## 4. `_build_inputs()` — 构建优化输入（含 Ledoit-Wolf 选项）

```python
def _build_inputs(window: pd.DataFrame,
                  shrink: bool = False) -> tuple[np.ndarray, np.ndarray]:
    af = _ann_factors(list(window.columns))
    mu = window.mean().values * af

    if shrink:
        lw = LedoitWolf().fit(window.values)   # 行 A
        daily_cov = lw.covariance_             # 行 B
    else:
        daily_cov = window.cov().values        # 行 C

    Sigma = daily_cov * np.sqrt(np.outer(af, af))
    return mu, Sigma
```

### Ledoit-Wolf 收缩的原理（行 A/B）

**问题背景**：用 3 年（~750天）数据估计 6×6 协方差矩阵，参数个数 = 6×7/2 = 21 个，样本量相对估计参数并不充裕，导致样本协方差矩阵（行 C）的估计**误差较大**——某些相关性被高估，某些被低估，最终导致优化器过拟合历史数据，样本外表现变差。

**Ledoit-Wolf 收缩（Ledoit & Wolf 2004）**：
```
Σ_shrink = (1 - δ) × Σ_sample + δ × μ_I × I
```
- `Σ_sample`：样本协方差矩阵（有估计误差但无偏差）
- `μ_I × I`：收缩目标，等比缩放的单位矩阵（有偏差但无估计误差）
- `δ`：收缩强度（由数据自动确定），在两者间取最优平衡

直观理解：把协方差矩阵往"更球形"（各资产波动率相等、相关性为零）的方向轻轻拉，减少极端相关性估计，提升样本外稳健性。

| 行 | 说明 |
|----|------|
| 行 A | `LedoitWolf().fit(window.values)`：用训练窗口的日收益率矩阵拟合，自动计算最优收缩系数 δ |
| 行 B | `.covariance_` 属性：拟合后的收缩协方差矩阵（仍是日频） |
| 行 C | `window.cov().values`：普通样本协方差矩阵（不收缩） |

---

## 5. `_max_sharpe()` — 最大夏普优化（滚动版）

```python
def _max_sharpe(mu: np.ndarray, Sigma: np.ndarray,
                rf: float = RISK_FREE_RATE) -> Optional[np.ndarray]:
    excess = mu - rf
    if np.all(excess <= 0):
        return np.ones(len(mu)) / len(mu)
    y = cp.Variable(len(mu))
    prob = cp.Problem(
        cp.Minimize(cp.quad_form(y, Sigma)),
        [excess @ y == 1, y >= 0],
    )
    prob.solve(solver=cp.CLARABEL, verbose=False)   # 行 A
    if prob.status not in ("optimal", "optimal_inaccurate") or y.value is None:
        return None
    w = y.value / y.value.sum()
    return np.clip(w, 0, None)                      # 行 B
```

与 `optimization.py` 中的 `max_sharpe()` 逻辑一致，两处差别：

| 行 | 说明 |
|----|------|
| 行 A | `verbose=False`：关闭求解器的日志输出，避免在循环中刷屏 |
| 行 B | `np.clip(w, 0, None)`：将所有负权重截断为 0，处理数值误差（内点法求解器可能返回 -1e-8 这样的极小负数） |

---

## 6. `_max_ret_vol_cap()` — 波动率约束下最大收益

```python
def _max_ret_vol_cap(mu: np.ndarray, Sigma: np.ndarray,
                     vol_max: float) -> Optional[np.ndarray]:
    n = len(mu)
    w = cp.Variable(n)
    prob = cp.Problem(
        cp.Maximize(mu @ w),
        [cp.sum(w) == 1, w >= 0, cp.quad_form(w, Sigma) <= vol_max ** 2],
    )
    prob.solve(solver=cp.CLARABEL, verbose=False)
    ...
    return np.clip(w.value, 0, None)
```

逻辑与 `optimization.py` 中的 `max_ret_vol_constrained()` 相同，此处是为 Walk-Forward 引擎的自包含实现。

---

## 7. `_max_sharpe_btc_cap()` — **BTC 权重上限约束**（核心新增）

```python
def _max_sharpe_btc_cap(mu: np.ndarray, Sigma: np.ndarray,
                         tickers: list[str],
                         rf: float = RISK_FREE_RATE,
                         btc_cap: float = BTC_CAP) -> Optional[np.ndarray]:
    excess = mu - rf
    if np.all(excess <= 0):
        return np.ones(len(mu)) / len(mu)
    n = len(mu)
    y = cp.Variable(n)
    constraints = [excess @ y == 1, y >= 0]
    if "BTC-USD" in tickers:
        btc_idx = tickers.index("BTC-USD")                     # 行 A
        constraints.append(y[btc_idx] <= btc_cap * cp.sum(y)) # 行 B
    prob = cp.Problem(cp.Minimize(cp.quad_form(y, Sigma)), constraints)
    ...
    w = y.value / y.value.sum()
    return np.clip(w, 0, None)
```

### BTC 上限约束的数学推导（行 A/B）

在 Markowitz-Tobin 变换空间中，权重 `w = y / sum(y)`，因此：
```
w_BTC = y_BTC / sum(y)
```
要约束 `w_BTC ≤ 10%`，等价于：
```
y_BTC / sum(y) ≤ 0.10
  ↕  （两边乘 sum(y)，sum(y) > 0 由约束 y >= 0 和 excess'y = 1 保证）
y_BTC ≤ 0.10 × sum(y)
```

这就是行 B 的 `y[btc_idx] <= btc_cap * cp.sum(y)`。注意 `cp.sum(y)` 是 cvxpy 的求和函数，返回标量表达式，整个约束是线性的（保持问题的凸性）。

| 行 | 说明 |
|----|------|
| 行 A | `tickers.index("BTC-USD")`：找到 BTC 在 tickers 列表中的位置索引，对应权重向量中的位置 |
| 行 B | 在原 Markowitz-Tobin 约束基础上，追加 BTC 上限的线性约束 |

---

## 8. `_rebalance_dates()` — 生成再平衡日期列表

```python
def _rebalance_dates(index: pd.DatetimeIndex,
                     first: str, freq: str = "YS") -> list[pd.Timestamp]:
    rng = pd.date_range(start=first, end=index[-1], freq=freq)   # 行 A
    dates = []
    for d in rng:
        later = index[index >= d]                                  # 行 B
        if len(later):
            dates.append(later[0])                                 # 行 C
    return sorted(set(dates))                                      # 行 D
```

| 标记 | 说明 |
|------|------|
| 行 A | `pd.date_range(freq="YS")`：`"YS"` 是"Year Start"频率，生成从 `first` 到数据末尾每年 1 月 1 日的日期序列（如 2017-01-01, 2018-01-01, ...） |
| 行 B | `index[index >= d]`：找到真实交易日历中**大于等于**该日期的第一个交易日。1 月 1 日通常是假日，实际交易在 1 月 2 日或 3 日 |
| 行 C | `later[0]`：取最近的实际交易日 |
| 行 D | `sorted(set())` 去重并排序（`set` 去重，`sorted` 升序），确保没有重复的再平衡日期 |

---

## 9. `run_strategy()` — Walk-Forward 核心引擎

这是整个项目最关键的函数，模拟了真实的动态投资过程。

```python
def run_strategy(returns: pd.DataFrame,
                 tickers: list[str],
                 strategy_fn,
                 first_rebal: str = "2017-01-01") -> tuple[pd.Series, pd.DataFrame]:
```

参数说明：
- `returns`：完整历史收益率 DataFrame
- `tickers`：本策略使用的资产子集
- `strategy_fn`：优化函数（lambda），接收训练窗口 DataFrame，返回权重数组
- `first_rebal`：第一次再平衡日期（也是样本外回测的起点）

```python
    rets = returns[tickers].copy()
    rebal_dates = _rebalance_dates(rets.index, first_rebal)  # 行 A

    weights  = None
    nav_vals: list[float] = []
    nav_idx:  list[pd.Timestamp] = []
    alloc_records: list[dict] = []

    for i, date in enumerate(rebal_dates):
```

**行 A** — 生成从 2017 年起每年一次的再平衡日期列表（约 9 个时间点）。

```python
        # ── 训练窗口 ──
        train_end   = rets.index[rets.index < date][-1]              # 行 B
        train_start = train_end - pd.DateOffset(years=TRAIN_YEARS)   # 行 C
        window = rets.loc[train_start:train_end].dropna()             # 行 D

        if len(window) < 100:                                         # 行 E
            continue
```

| 标记 | 说明 |
|------|------|
| 行 B | 找到再平衡日当天**之前**的最后一个交易日（即训练数据的最后一天），不能用再平衡日本身，否则泄露当天数据 |
| 行 C | `pd.DateOffset(years=3)`：向前推 3 年。DateOffset 会正确处理闰年（366 天）和月份边界 |
| 行 D | `.loc[start:end]`：切取训练窗口；`.dropna()`：确保所有资产在该窗口内都有数据（BTC 2014 年前无数据的行被删除） |
| 行 E | 若训练样本不足 100 天（极端情况，如 2017 年前的初始期），跳过本次再平衡，用等权组合作为默认 |

```python
        new_weights = strategy_fn(window)                            # 行 F
        if new_weights is None:
            new_weights = np.ones(len(tickers)) / len(tickers)
        weights = new_weights

        alloc_records.append({"date": date,
                               **dict(zip(tickers, weights))})       # 行 G
```

| 标记 | 说明 |
|------|------|
| 行 F | 调用策略函数（如 `lambda w: _max_sharpe(*_build_inputs(w))`），传入训练窗口 DataFrame，返回权重数组 |
| 行 G | 记录本次再平衡的日期和权重，用于后续生成滚动权重图 |

```python
        # ── 持有期 ──
        hold_end = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else rets.index[-1]  # 行 H
        hold = rets.loc[date:hold_end].iloc[:-1] if i + 1 < len(rebal_dates) \         # 行 I
               else rets.loc[date:]

        hold = hold.fillna(0)                                         # 行 J
        port_ret = hold[tickers].values @ weights                     # 行 K
        start_val = nav_vals[-1] if nav_vals else 1.0                 # 行 L
        cum = start_val * np.cumprod(1 + port_ret)                   # 行 M
        nav_vals.extend(cum.tolist())
        nav_idx.extend(hold.index.tolist())
```

| 标记 | 说明 |
|------|------|
| 行 H | 持有期终点：下一个再平衡日（如果有），否则到数据末尾 |
| 行 I | `.iloc[:-1]` 去掉持有期的最后一天（该天将作为下一期的起点，避免重复计算）。最后一期（无下一个再平衡日）则持有到数据末尾 |
| 行 J | `fillna(0)`：某些资产在某些日期可能无数据（如节假日），用 0 填充，等价于该天持有不产生收益 |
| 行 K | `hold[tickers].values @ weights`：矩阵乘法，得到每天的**组合日收益率**序列。`values` 是 (T_hold × n) 的 numpy 矩阵，`weights` 是 (n,) 向量，结果是 (T_hold,) 向量 |
| 行 L | `start_val`：本段持有期的起始 NAV 值（从上一段结束时的净值延续） |
| 行 M | `np.cumprod(1 + port_ret)`：累积乘积，计算每天净值。乘以 `start_val` 使净值曲线连续衔接 |

```python
    nav = pd.Series(nav_vals, index=nav_idx)
    nav = nav[~nav.index.duplicated(keep="last")]                     # 行 N
    allocs = pd.DataFrame(alloc_records).set_index("date") if alloc_records else pd.DataFrame()
    return nav, allocs
```

**行 N** — `~nav.index.duplicated(keep="last")`：去除重复日期索引（再平衡日的边界处理可能产生重复），保留最后一个值（即新权重下的首日净值）。

---

## 10. `_metrics()` — 计算回测绩效指标

```python
def _metrics(nav: pd.Series) -> dict:
    daily_ret = nav.pct_change().dropna()
    n_days    = len(daily_ret)
    ann_ret   = (nav.iloc[-1] / nav.iloc[0]) ** (365 / n_days) - 1   # 行 A
    ann_vol   = daily_ret.std() * np.sqrt(252)                        # 行 B
    sharpe    = (ann_ret - RISK_FREE_RATE) / ann_vol
    roll_max  = nav.cummax()
    max_dd    = ((nav - roll_max) / roll_max).min()
    ...
```

| 标记 | 说明 |
|------|------|
| 行 A | **几何年化收益率**（CAGR）：`(终值/初值)^(365/天数) - 1`。注意这里用了 365（不是 252），因为 NAV 序列中 BTC 全年参与，用日历天数年化更准确。与 `asset_stats.py` 用算术均值年化不同，CAGR 是真实的复利增长率 |
| 行 B | 年化波动率用 252（交易日）标准化，因为 `pct_change()` 只在有交易的日期产生收益，实际只有约 252 个点/年 |

> **为什么 ann_ret 用 365、ann_vol 用 252？**  
> ann_ret 是端值计算（`最终NAV/初始NAV`），受数据时间跨度影响，用日历天数（365）反映实际持有时间；ann_vol 是波动率，基于日收益率序列，该序列只在交易日有数据（约 252/年），用 252 标准化。

---

## 11. `plot_nav()` — 净值曲线图

```python
def plot_nav(navs: dict[str, pd.Series]):
    fig, ax = plt.subplots(figsize=(13, 6))
    for name, nav in navs.items():
        ax.plot(nav.index, nav.values,
                label=name, color=COLORS.get(name), linewidth=1.6)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ...
```

`COLORS.get(name)` 按策略名查颜色字典，若 name 不在字典中则返回 None，matplotlib 会自动分配颜色。6 条线用 6 种颜色在同一坐标轴上绘制，x 轴只显示年份。

---

## 12. `plot_btc_allocation()` — 滚动权重堆积图

```python
def plot_btc_allocation(allocs_with: pd.DataFrame, allocs_without: pd.DataFrame):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, (allocs, title) in zip(axes, [...]):
        cols   = [c for c in allocs.columns if c in ASSET_LABELS]    # 行 A
        labels = [ASSET_LABELS[c] for c in cols]
        ax.stackplot(allocs.index,
                     [allocs[c].values for c in cols],               # 行 B
                     labels=labels, alpha=0.8)
```

| 标记 | 说明 |
|------|------|
| 行 A | 过滤出真正是资产的列（排除可能混入的 `date` 列或其他元数据列） |
| 行 B | `ax.stackplot(x, y1, y2, ...)` 堆积面积图：每个时间点各资产权重堆叠到 1（因为权重之和为 1）。`[allocs[c].values for c in cols]` 是列表推导，生成每列的值数组 |

---

## 13. `main()` — 主流程与策略定义

```python
def main():
    returns = load_returns()
    all_tickers    = [c for c in returns.columns]
    no_btc_tickers = [c for c in all_tickers if c != "BTC-USD"]

    strategies = {
        "Max Sharpe (w/ BTC)": (
            all_tickers,
            lambda w: _max_sharpe(*_build_inputs(w)),         # 行 A
        ),
        "LW Sharpe + BTC ≤10%": (
            all_tickers,
            lambda w: _max_sharpe_btc_cap(
                *_build_inputs(w, shrink=True),               # 行 B
                tickers=list(w.columns)
            ),
        ),
        "Max Sharpe (w/o BTC)": (
            no_btc_tickers,
            lambda w: _max_sharpe(*_build_inputs(w)),
        ),
        "Vol ≤ 12% (w/ BTC)": (
            all_tickers,
            lambda w: _max_ret_vol_cap(*_build_inputs(w), vol_max=VOL_LIMIT),
        ),
        "Equal Weight": (
            all_tickers,
            lambda w: np.ones(len(all_tickers)) / len(all_tickers),  # 行 C
        ),
        "60/40 SPY/TLT": (
            ["SPY", "TLT"],
            lambda w: np.array([0.60, 0.40]),                         # 行 D
        ),
    }
```

| 标记 | 说明 |
|------|------|
| 行 A | `lambda w: ...`：`w` 是训练窗口 DataFrame，由 `run_strategy()` 调用时传入。`*_build_inputs(w)` 解包返回的 `(mu, Sigma)` 元组传入优化函数 |
| 行 B | 推荐策略：`shrink=True` 启用 Ledoit-Wolf 收缩，同时传入 `tickers=list(w.columns)` 供 BTC 上限约束找到 BTC 的索引位置 |
| 行 C | Equal Weight 策略完全不做优化，每次直接返回等权向量（每个资产 1/6），作为基准策略 |
| 行 D | 固定 60% SPY + 40% TLT，经典股债平衡组合，是金融学中最常用的基准，用于对比主动优化策略的价值 |

```python
    navs:   dict[str, pd.Series]    = {}
    allocs: dict[str, pd.DataFrame] = {}

    for name, (tickers, fn) in strategies.items():
        print(f"Running: {name} ...", end=" ", flush=True)
        nav, alloc = run_strategy(returns, tickers, fn)       # 行 E
        navs[name]   = nav
        allocs[name] = alloc
        print(f"done  ({nav.index[0].date()} → {nav.index[-1].date()}, "
              f"final NAV={nav.iloc[-1]:.2f})")
```

**行 E** — 依次执行 6 个策略，每次调用完整的 Walk-Forward 引擎，耗时较长（每个策略约 1–3 秒，总计约 10 秒）。`flush=True` 强制立即刷新输出缓冲区，使进度在循环中实时显示。

```python
    rows = {name: _metrics(nav) for name, nav in navs.items()}
    summary = pd.DataFrame(rows).T                            # 行 F
    summary.to_csv(OUT_DIR / "wf_summary.csv")

    plot_nav(navs)
    plot_btc_allocation(allocs["Max Sharpe (w/ BTC)"],
                        allocs["Max Sharpe (w/o BTC)"])
    plot_summary_table(summary)
```

**行 F** — `pd.DataFrame(rows)` 以策略名为列，`.T` 转置使策略名成为行索引，每行是一个策略的绩效指标。

---

## 14. Walk-Forward 方法论总结

```
时间轴示意：

2014  2015  2016  2017  2018  2019  2020  2021  2022  2023  2024  2025  2026
|-----|-----|-----|  ↑   |-----|-----|-----|-----|-----|-----|-----|-----|
                   第1次再平衡
      [===训练窗口===]   [=持有期=]
            [===训练窗口===]   [=持有期=]
                  [===训练窗口===]   [=持有期=]
                        ...
```

- **训练窗口滚动**：每年向前移动一年，始终使用最近 3 年数据
- **样本外持有**：每段持有期完全基于再平衡时的权重，不做调整
- **无未来数据泄露**：训练窗口严格在再平衡日之前，持有期在再平衡日之后

---

## 15. 输出文件

| 文件 | 说明 |
|------|------|
| `data/wf_summary.csv` | 6 种策略的年化收益/波动/夏普/最大回撤（样本外 2017–2026） |
| `data/wf_nav.png` | 6 条净值曲线（含 $1 起始增长曲线，颜色区分策略） |
| `data/wf_weights.png` | 两张堆积面积图（含BTC / 不含BTC 的滚动权重变化） |
| `data/wf_summary_table.png` | 绩效汇总表格图（用于报告） |

---

## 16. 与 `optimization.py` 的关键差异

| 对比项 | optimization.py | walk_forward.py |
|--------|-----------------|-----------------|
| 数据使用 | 全部历史数据（样本内） | 滚动训练窗口（样本外） |
| 协方差估计 | 样本协方差 | 可选 Ledoit-Wolf 收缩 |
| BTC 约束 | 无上限 | 可设上限（默认 10%） |
| 过拟合风险 | 高 | 低（真实模拟） |
| 结论可靠性 | 参考价值（展示机会集） | 可作为投资建议依据 |

---

*前置依赖：必须先运行 `download_data.py` 生成 `returns.csv`。此脚本是整个项目的结论性脚本，其输出结果支撑最终投资建议。*
