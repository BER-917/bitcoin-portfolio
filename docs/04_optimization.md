# optimization.py — 逐行代码说明

> **功能定位**：项目第三阶段（样本内优化）。用 Markowitz 均值-方差框架对全历史数据做组合优化，实现 4 种策略（最大夏普、波动率约束、CVaR 约束），并画出含/不含 BTC 的有效前沿对比图。
>
> ⚠️ 注意：这是**样本内（in-sample）**结果，使用了全部历史数据，存在过拟合风险。真正的样本外验证见 `walk_forward.py`。

---

## 1. 模块导入

```python
from __future__ import annotations
import pandas as pd
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from typing import Optional
```

| 库 | 用途 |
|----|------|
| `from __future__ import annotations` | Python 3.7–3.9 的兼容性声明，使类型注解中可以使用 `list[str]`、`np.ndarray \| None` 等现代语法，否则需要 `from typing import List` |
| `cvxpy as cp` | 凸优化建模库（Convex Python），可描述优化问题的目标函数和约束，自动调用底层求解器 |
| `matplotlib.ticker` | 坐标轴刻度格式化，但在此脚本中实际未被调用（导入但未使用） |
| `typing.Optional` | 类型注解用：`Optional[np.ndarray]` 等价于 `np.ndarray | None`，表示函数可能返回 None（优化失败时） |

---

## 2. 常量定义

```python
RISK_FREE_RATE   = 0.05
BTC_ANNUAL_DAYS  = 365
EQUITY_ANNUAL_DAYS = 252
CVAR_ALPHA       = 0.05   # 95% CVaR
```

`CVAR_ALPHA = 0.05` 表示 CVaR 计算使用 **95% 置信水平**：关注最差 5% 的情景（即尾部风险）。α 越小，关注的尾部越极端，约束越严格。

---

## 3. `build_inputs()` — 构建优化输入参数

```python
def build_inputs(returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    common  = returns.dropna()                    # 行 A
    tickers = list(common.columns)

    ann_factors = np.array([                      # 行 B
        BTC_ANNUAL_DAYS if t == "BTC-USD" else EQUITY_ANNUAL_DAYS
        for t in tickers
    ])
    mu = common.mean().values * ann_factors        # 行 C

    daily_cov    = common.cov().values             # 行 D
    factor_matrix = np.sqrt(np.outer(ann_factors, ann_factors))  # 行 E
    Sigma = daily_cov * factor_matrix              # 行 F

    return mu, Sigma, tickers
```

### 逐行详解

**行 A** — `returns.dropna()`  
只保留所有资产均有数据的公共日期区间（BTC 上线后，约 2014 年 9 月至今）。这保证 μ 和 Σ 基于相同的样本窗口计算。

**行 B** — 年化因子向量  
列表推导式，生成与 `tickers` 顺序对应的年化天数数组。如 tickers = ["SPY", "GLD", "BTC-USD", ...]，则 ann_factors = [252, 252, 365, ...]。

**行 C** — 年化预期收益向量 μ：
```
μ_i = mean(r_i^{daily}) × annualization_factor_i
```
`common.mean()` 返回 pandas Series，`.values` 转为 numpy 数组，再逐元素乘年化因子。

**行 D** — 日频协方差矩阵：
```
daily_cov_{ij} = Cov(r_i^{daily}, r_j^{daily})
```
`.cov()` 计算样本协方差矩阵（除以 N-1），`.values` 转为 numpy 数组。

**行 E** — 混合年化因子矩阵：
```python
factor_matrix = np.sqrt(np.outer(ann_factors, ann_factors))
```
`np.outer(a, b)` 计算外积（矩阵）：`outer[i,j] = a[i] × b[j]`。

数学推导：对资产 i（年化因子 n_i）和 j（年化因子 n_j）：
```
Cov(annual_i, annual_j) = Cov(daily_i × n_i, daily_j × n_j)
                        = n_i × n_j × Cov(daily_i, daily_j)
```
但此处代码用的是 `√(n_i × n_j)` 而非 `n_i × n_j`，这是为了**对称处理异频资产**的近似方法——使同类资产（252×252 → 252）和跨类资产（252×365 → √(252×365)）的年化结果量级合理。这不是完全精确的数学推导，而是一种工程近似。

**行 F** — 年化协方差矩阵 Σ。

---

## 4. `max_sharpe()` — 最大化夏普比率

```python
def max_sharpe(mu, Sigma, rf=RISK_FREE_RATE) -> np.ndarray:
    n      = len(mu)
    excess = mu - rf                          # 行 A
    if np.all(excess <= 0):                   # 行 B
        return np.ones(n) / n

    y = cp.Variable(n)                        # 行 C
    constraints = [
        excess @ y == 1,                      # 行 D
        y >= 0,                               # 行 E
    ]
    prob = cp.Problem(cp.Minimize(cp.quad_form(y, Sigma)), constraints)  # 行 F
    prob.solve(solver=cp.CLARABEL)            # 行 G
    if prob.status not in ("optimal", "optimal_inaccurate") or y.value is None:
        return np.ones(n) / n                 # 行 H
    w = y.value / y.value.sum()               # 行 I
    return w
```

### Markowitz-Tobin 变换技巧

直接最大化夏普比率是一个**分式规划**（fractional programming）问题，非凸：
```
max  (μ'w - rf) / √(w'Σw)     非凸，难以直接求解
s.t. 1'w = 1, w ≥ 0
```

Tobin 分离定理的数学技巧：令 `y = w / ((μ-rf)'w)`，则原问题等价为**凸二次规划**：
```
min  y'Σy
s.t. (μ - rf)'y = 1          ← 归一化约束，等价于"超额收益=1"
     y ≥ 0
```
求解得到 y 后，权重 `w = y / sum(y)` 即为最大夏普组合。

| 标记 | 说明 |
|------|------|
| 行 A | `excess = μ - rf`：各资产超额收益向量 |
| 行 B | 如果所有资产超额收益均 ≤ 0（熊市/高利率环境），最大夏普组合无意义，退化为等权组合 |
| 行 C | `cp.Variable(n)`：声明 n 维优化变量向量 y |
| 行 D | `excess @ y == 1`：线性约束（`@` 是矩阵乘法，此处为向量内积） |
| 行 E | `y >= 0`：禁止卖空约束（逐元素不等式） |
| 行 F | `cp.quad_form(y, Sigma)`：计算 y'Σy（二次型），等价于组合方差；`cp.Minimize()` 包装为最小化目标 |
| 行 G | 调用 CLARABEL 求解器（比 OSQP、SCS 更稳定的内点法求解器） |
| 行 H | 求解失败时的回退：等权组合 |
| 行 I | 将 y 归一化为权重 w，`y.value.sum()` 即 `(μ-rf)'w` 的倒数 |

---

## 5. `min_vol_target_return()` — 最小方差（给定目标收益）

```python
def min_vol_target_return(mu, Sigma, target_ret: float) -> np.ndarray | None:
    n = len(mu)
    w = cp.Variable(n)
    constraints = [cp.sum(w) == 1, w >= 0, mu @ w >= target_ret]  # 行 A
    prob = cp.Problem(cp.Minimize(cp.quad_form(w, Sigma)), constraints)
    prob.solve(solver=cp.CLARABEL)
    ...
    return w.value
```

**行 A** 的三个约束：
1. `cp.sum(w) == 1`：权重之和为 1（全额投资）
2. `w >= 0`：禁止卖空
3. `mu @ w >= target_ret`：组合预期收益不低于目标值

这个函数被 `efficient_frontier()` 循环调用 60 次，每次给不同的 `target_ret`，描绘出有效前沿上的点。

---

## 6. `max_ret_vol_constrained()` — 波动率约束下最大化收益

```python
def max_ret_vol_constrained(mu, Sigma, vol_max: float) -> np.ndarray | None:
    n = len(mu)
    w = cp.Variable(n)
    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        cp.quad_form(w, Sigma) <= vol_max ** 2,   # 行 A
    ]
    prob = cp.Problem(cp.Maximize(mu @ w), constraints)
    ...
```

**行 A** — 波动率约束：
```
w'Σw ≤ vol_max²
```
注意是对**方差**做约束（`vol_max²`），因为方差是凸函数，而标准差（开方后）不是凸的，直接约束标准差会破坏问题的凸性。cvxpy 要求所有约束必须是凸形式。

目标函数 `cp.Maximize(mu @ w)` 在给定波动率上限内寻找收益最高的组合，对应有效前沿上"波动率 = vol_max"处的点。

---

## 7. `min_vol_cvar_constrained()` — CVaR 约束下最小化波动率

这是本脚本数学上最复杂的函数，实现了 **Mean-CVaR 优化**。

```python
def min_vol_cvar_constrained(mu, Sigma, returns_daily: pd.DataFrame,
                              cvar_limit: float, alpha=CVAR_ALPHA) -> np.ndarray | None:
    common = returns_daily.dropna()
    R = common.values             # 行 A：历史日收益率矩阵，shape = (T, n)
    T, n = R.shape

    w = cp.Variable(n)            # 权重向量
    z = cp.Variable()             # 行 B：VaR（在险价值）变量
    s = cp.Variable(T)            # 行 C：每个历史情景的超额损失变量
```

### CVaR 的数学形式

**VaR（在险价值）**：在置信水平 (1-α) 下的最大损失：
```
VaR_α = min{ v : P(Loss > v) ≤ α }
```

**CVaR（条件在险价值 / 期望损失 ES）**：超过 VaR 的平均损失：
```
CVaR_α(w) = VaR_α + (1 / αT) × Σ max(-R_t'w - VaR_α, 0)
```

**线性化技巧**（Rockafellar & Uryasev 2000）：引入辅助变量 `s_t = max(-R_t'w - z, 0)` 将 max 函数线性化：

```python
    portfolio_ret = R @ w                              # 行 D：T个情景下的组合日收益
    cvar = z + (1 / (alpha * T)) * cp.sum(s)          # 行 E：CVaR 表达式

    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        s >= 0,                                        # 行 F：s_t ≥ 0
        s >= -portfolio_ret - z,                       # 行 G：s_t ≥ -r_t - z
        cvar <= cvar_limit,                            # 行 H：CVaR ≤ 限制
    ]
    prob = cp.Problem(cp.Minimize(cp.quad_form(w, Sigma)), constraints)
```

| 标记 | 说明 |
|------|------|
| 行 A | `R` 的每行是一个历史日期，每列是一个资产的日收益率 |
| 行 B | `z` 是 VaR 的近似（优化变量，由求解器确定最优值） |
| 行 C | `s` 是 T 维向量，`s_t` 表示第 t 个情景下超过 VaR 的损失 |
| 行 D | `R @ w`：矩阵乘向量，得到 T 个历史情景下组合的日收益率序列 |
| 行 E | CVaR = VaR + (1/αT)×Σs_t，这是 CVaR 的 Rockafellar-Uryasev 线性化公式 |
| 行 F | `s_t ≥ 0`：损失不能为负（没有超过 VaR 的情景，超额损失为 0） |
| 行 G | `s_t ≥ -r_t - z`：当组合日亏损超过 VaR（即 -r_t > z），`s_t` 捕捉超额部分 |
| 行 H | 约束 CVaR 不超过 `cvar_limit`（如每日 3%），结合行 F/G 共同定义有效约束 |

---

## 8. `efficient_frontier()` — 生成有效前沿

```python
def efficient_frontier(mu, Sigma, n_points=60) -> tuple[np.ndarray, np.ndarray]:
    mu_min  = mu.min()
    mu_max  = mu.max()
    targets = np.linspace(mu_min * 1.01, mu_max * 0.99, n_points)  # 行 A
    vols, rets = [], []
    for t in targets:
        w = min_vol_target_return(mu, Sigma, t)  # 行 B
        if w is not None:
            vol = np.sqrt(w @ Sigma @ w)          # 行 C
            ret = mu @ w
            vols.append(vol)
            rets.append(ret)
    return np.array(vols), np.array(rets)
```

| 标记 | 说明 |
|------|------|
| 行 A | `np.linspace()` 在 [最低预期收益×1.01, 最高预期收益×0.99] 之间均匀取 60 个目标收益。乘以 1.01/0.99 是为了留出一点余量，避免边界处优化可能的数值不稳定 |
| 行 B | 对每个目标收益调用最小方差优化，得到有效前沿上的一个点 |
| 行 C | `np.sqrt(w @ Sigma @ w)`：计算组合波动率（方差开方） |

有效前沿是金融学的核心概念：在**相同波动率**下收益最高（或**相同收益**下波动率最低）的所有组合的集合。有效前沿左上方的点是无法达到的，右下方的点是次优的。

---

## 9. `portfolio_metrics()` — 计算组合绩效指标

```python
def portfolio_metrics(w, mu, Sigma, rf=RISK_FREE_RATE) -> dict:
    ret    = float(mu @ w)
    vol    = float(np.sqrt(w @ Sigma @ w))
    sharpe = (ret - rf) / vol if vol > 0 else np.nan
    return {"Return": ret, "Volatility": vol, "Sharpe": sharpe}
```

`float()` 将 numpy 标量转换为 Python float，避免序列化时出现 numpy 类型问题。`w @ Sigma @ w` 是二次型计算，等价于 `w.T @ Sigma @ w`（numpy 1D 数组自动处理转置）。

---

## 10. `plot_efficient_frontier_comparison()` — 有效前沿对比图

```python
def plot_efficient_frontier_comparison(...):
    vols_all, rets_all = efficient_frontier(mu_all, Sigma_all)   # 含 BTC 前沿
    vols_no,  rets_no  = efficient_frontier(mu_no,  Sigma_no)    # 不含 BTC 前沿
    ax.plot(vols_all * 100, rets_all * 100, "b-",  ...)          # 蓝色实线
    ax.plot(vols_no  * 100, rets_no  * 100, "r--", ...)          # 红色虚线
```

`vols * 100` 和 `rets * 100`：将小数（如 0.25）转换为百分比（25），使坐标轴显示 `25%` 而非 `0.25`。

```python
    for i, t in enumerate(tickers_all):
        ax.scatter(np.sqrt(Sigma_all[i, i]) * 100, mu_all[i] * 100, ...)  # 行 A
        ax.annotate(ASSET_LABELS.get(t, t), ...)                           # 行 B
```

**行 A** — `Sigma_all[i, i]` 是协方差矩阵对角线元素，即资产 i 的方差，开方得标准差（年化波动率）。这样每个单独资产也作为散点标注在图上，直观显示它们相对于有效前沿的位置。

**行 B** — `ax.annotate()` 在散点旁添加文字标注，`xytext=(6, 4)` 表示标签相对于点偏移 6 和 4 个点单位（offset points，非数据单位）。

```python
    ax.axvline(10, color="gray", linestyle=":", ...)   # 10% 波动率约束线
    ax.axvline(15, color="gray", linestyle="--", ...)  # 15% 波动率约束线
```

垂直参考线帮助读者直观看到波动率约束组合（`Vol ≤ 10%` 和 `Vol ≤ 15%`）对应有效前沿的哪个位置。

---

## 11. `plot_weights()` — 权重饼图

```python
def plot_weights(weights_dict: dict, title: str, filename: str):
    fig, axes = plt.subplots(1, len(weights_dict), figsize=(5 * len(weights_dict), 5))
    ...
    for ax, (label, (w, tickers)) in zip(axes, weights_dict.items()):
        nonzero = [(l, v) for l, v in zip(labels, w) if v > 0.005]  # 行 A
        if nonzero:
            ls, vs = zip(*nonzero)                                   # 行 B
            ax.pie(vs, labels=ls, autopct="%1.1f%%", startangle=90, ...)
```

| 标记 | 说明 |
|------|------|
| 行 A | 过滤权重 < 0.5% 的资产，避免饼图出现极小的几乎不可见的扇区 |
| 行 B | `zip(*nonzero)` 是解压操作：将 `[(l1,v1),(l2,v2),...]` 转置为 `[l1,l2,...]` 和 `[v1,v2,...]` |
| `autopct="%1.1f%%"` | 在饼图每个扇区显示百分比标签，格式为 1 位小数（如 `34.5%`） |
| `startangle=90` | 第一个扇区从 12 点钟方向开始，使饼图视觉上更整洁 |

---

## 12. `main()` — 主流程

```python
def main():
    returns = load_returns()

    # 构建两套输入：含 BTC 和不含 BTC
    mu_all, Sigma_all, tickers_all = build_inputs(returns)
    returns_no = returns.drop(columns=["BTC-USD"])
    mu_no, Sigma_no, tickers_no = build_inputs(returns_no)

    results = {}

    # 策略 1：最大夏普（含 BTC）
    w = max_sharpe(mu_all, Sigma_all)
    results["Max Sharpe (w/ BTC)"] = (w, tickers_all, portfolio_metrics(w, mu_all, Sigma_all))

    # 策略 2：最大夏普（不含 BTC）
    w = max_sharpe(mu_no, Sigma_no)
    results["Max Sharpe (w/o BTC)"] = (w, tickers_no, portfolio_metrics(w, mu_no, Sigma_no))

    # 策略 3/4：波动率约束 10%/15%
    w = max_ret_vol_constrained(mu_all, Sigma_all, vol_max=0.10)
    w = max_ret_vol_constrained(mu_all, Sigma_all, vol_max=0.15)

    # 策略 5：CVaR ≤ 3% 日尾部损失
    w = min_vol_cvar_constrained(mu_all, Sigma_all, returns.dropna(), cvar_limit=0.03)
```

`results` 字典的值格式为 `(权重数组, ticker列表, 绩效指标字典)` 三元组，统一格式便于后续绘图和输出。

---

## 13. 输出文件

| 文件 | 说明 |
|------|------|
| `data/optimization_results.csv` | 各策略的资产权重 + 收益/波动/夏普指标 |
| `data/efficient_frontier.png` | 含/不含 BTC 有效前沿对比，附最大夏普点和资产散点 |
| `data/weights_with_btc.png` | 含 BTC 各策略权重饼图（4 个） |
| `data/weights_without_btc.png` | 不含 BTC 策略权重饼图 |

---

*前置依赖：必须先运行 `download_data.py`。`walk_forward.py` 对此脚本的优化器做了改进（加入 Ledoit-Wolf 收缩），参见文档 05。*
