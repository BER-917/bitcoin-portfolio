# dashboard/app.py — 逐行代码说明

> **功能定位**：项目第四阶段（交互式仪表盘）。基于 Streamlit 框架构建一个可在浏览器中运行的投资组合优化工具，将 `analysis/` 下所有脚本的核心计算逻辑重新集成为可交互版本。用户可以通过侧边栏控件实时调整参数，所有图表和指标即时响应更新。
>
> **启动命令**：`python -m streamlit run dashboard/app.py`  
> **访问地址**：`http://localhost:8501`

---

## 整体架构

```
app.py
├── 导入 & 常量
├── 后端函数（纯计算，与 UI 无关）
│   ├── load_returns()          ← 带缓存的数据加载
│   ├── build_inputs()          ← 构建 μ 和 Σ（含 Ledoit-Wolf 选项）
│   ├── max_sharpe()            ← 最大夏普优化（含 BTC 上限选项）
│   ├── max_ret_vol_cap()       ← 波动率约束优化（含 BTC 上限选项）
│   ├── min_cvar()              ← CVaR 最小化优化
│   ├── compute_cvar()          ← 历史 CVaR 计算（用于 KPI 展示）
│   ├── portfolio_metrics()     ← 组合绩效汇总
│   ├── efficient_frontier()    ← 有效前沿点集
│   └── backtest_nav()          ← 简单持有期净值回测
└── UI 层（Streamlit 渲染逻辑）
    ├── 页面配置 & 标题
    ├── 侧边栏（5 组控件）
    ├── 核心计算（触发优化）
    ├── KPI 指标行（5 个 metric）
    └── 四个标签页
        ├── Tab1: 权重饼图 + 表格
        ├── Tab2: 有效前沿（Plotly 交互）
        ├── Tab3: 资产统计 + 相关矩阵
        └── Tab4: 净值回测曲线
```

> **Streamlit 的执行模型**：每次用户操作（点击、拖动滑块）都会**从头到尾重新执行整个脚本**。这与传统 GUI 框架（回调函数）完全不同。因此代码的顺序就是渲染顺序，`@st.cache_data` 用于避免每次重新运行都重复读取文件。

---

## 1. 模块导入

```python
from __future__ import annotations

import streamlit as st
import pandas as pd
import numpy as np
import cvxpy as cp
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from sklearn.covariance import LedoitWolf
from typing import Optional
```

| 库 | 用途 | 与 analysis/ 的区别 |
|----|------|-------------------|
| `streamlit as st` | Web UI 框架，所有 `st.xxx()` 调用渲染界面组件 | analysis/ 中无此库 |
| `plotly.graph_objects as go` | 交互式图表库（低层 API），支持鼠标悬停、缩放、点击 | analysis/ 用 matplotlib（静态图） |
| `plotly.express as px` | Plotly 高层 API，`px.imshow()` 一行生成热力图 | — |
| `sklearn.covariance.LedoitWolf` | 协方差收缩估计（同 walk_forward.py） | — |
| 其余 | 同 analysis/ 脚本 | — |

---

## 2. 常量与资产元数据

```python
DATA_DIR = Path(__file__).parent.parent / "data"

RISK_FREE_RATE  = 0.05
BTC_ANNUAL_DAYS = 365
EQ_ANNUAL_DAYS  = 252
```

路径解析：`__file__` = `dashboard/app.py` → `.parent` = `dashboard/` → `.parent` = `bitcoin_portfolio/` → `/ "data"` = `bitcoin_portfolio/data/`。与 analysis/ 脚本的路径逻辑完全对称。

```python
ASSET_META = {
    "SPY":     {"label": "US Equity (SPY)",     "class": "Equity"},
    "GLD":     {"label": "Gold (GLD)",           "class": "Commodity"},
    "TLT":     {"label": "LT Treasury (TLT)",    "class": "Fixed Income"},
    "VEU":     {"label": "Intl Equity (VEU)",    "class": "Equity"},
    "BTC-USD": {"label": "Bitcoin (BTC)",        "class": "Crypto"},
    "QAI":     {"label": "Hedge Fund ETF (QAI)", "class": "Alternative"},
}
```

比 analysis/ 脚本的 `ASSET_LABELS` 字典更丰富：每个资产额外包含 `"class"` 字段（资产类别），用于侧边栏的 checkbox 标签显示，帮助用户理解每种资产的类别归属。

---

## 3. `load_returns()` — 带缓存的数据加载

```python
@st.cache_data                      # 行 A
def load_returns() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "returns.csv", index_col=0, parse_dates=True)
```

**行 A** — `@st.cache_data` 是 Streamlit 的缓存装饰器，核心机制：

```
第 1 次调用 → 执行函数体 → 结果存入内存缓存
第 2+ 次调用（相同参数）→ 直接返回缓存结果，不重新读取文件
```

由于 Streamlit 每次用户交互都重新执行整个脚本，如果没有 `@st.cache_data`，每次拖动滑块都会重新读取 CSV 文件（约 1.2 MB），造成明显卡顿。有缓存后，文件只在应用启动时读取一次。

`index_col=0, parse_dates=True` 同 analysis/ 脚本（将第一列设为日期索引）。

---

## 4. `ann_factor()` — 年化基数查询

```python
def ann_factor(ticker: str) -> int:
    return BTC_ANNUAL_DAYS if ticker == "BTC-USD" else EQ_ANNUAL_DAYS
```

三元表达式简化版：BTC 返回 365，其余返回 252。逻辑与 analysis/ 脚本完全相同，此处内联为单行函数。

---

## 5. `build_inputs()` — 构建优化输入（默认启用收缩）

```python
def build_inputs(returns: pd.DataFrame,
                 shrink: bool = True) -> tuple[np.ndarray, np.ndarray, list[str]]:
    common  = returns.dropna()
    tickers = list(common.columns)
    af = np.array([ann_factor(t) for t in tickers])
    mu = common.mean().values * af
    if shrink:
        lw = LedoitWolf().fit(common.values)
        daily_cov = lw.covariance_
    else:
        daily_cov = common.cov().values
    Sigma = daily_cov * np.sqrt(np.outer(af, af))
    return mu, Sigma, tickers
```

与 `walk_forward.py` 的 `_build_inputs()` 逻辑完全相同，但有一处重要差异：**默认值 `shrink=True`**（walk_forward 默认 False，需显式传入 `shrink=True`）。

仪表盘中 Ledoit-Wolf 是默认开启的，因为面向最终用户展示应使用最稳健的估计方法。用户可以通过侧边栏的 checkbox 关闭它进行对比。

---

## 6. `max_sharpe()` — 最大夏普（统一接口）

```python
def max_sharpe(mu, Sigma, rf=RISK_FREE_RATE,
               btc_cap: Optional[float] = None,
               tickers: Optional[list[str]] = None) -> Optional[np.ndarray]:
    excess = mu - rf
    if np.all(excess <= 0):
        return np.ones(len(mu)) / len(mu)
    y = cp.Variable(len(mu))
    constraints = [excess @ y == 1, y >= 0]
    if btc_cap is not None and tickers and "BTC-USD" in tickers:  # 行 A
        idx = tickers.index("BTC-USD")
        constraints.append(y[idx] <= btc_cap * cp.sum(y))        # 行 B
    prob = cp.Problem(cp.Minimize(cp.quad_form(y, Sigma)), constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)
    if prob.status not in ("optimal", "optimal_inaccurate") or y.value is None:
        return None
    return np.clip(y.value / y.value.sum(), 0, None)
```

相比 analysis/ 脚本，此版本将 BTC 上限约束**内置在函数参数中**（`btc_cap` 和 `tickers`），而不是作为独立函数 `_max_sharpe_btc_cap()`。这减少了仪表盘的函数数量，使调用方式更统一。

| 标记 | 说明 |
|------|------|
| 行 A | 三重条件：① `btc_cap is not None`（用户开启了上限约束）；② `tickers` 不为空；③ BTC 在当前选中资产中。只有三个条件同时满足才添加 BTC 约束 |
| 行 B | Markowitz-Tobin 空间中的 BTC 上限：`y_BTC ≤ btc_cap × Σy`，推导见 `05_walk_forward.md` |

---

## 7. `max_ret_vol_cap()` — 波动率约束优化（含 BTC 上限）

```python
def max_ret_vol_cap(mu, Sigma, vol_max: float,
                    btc_cap: Optional[float] = None,
                    tickers: Optional[list[str]] = None) -> Optional[np.ndarray]:
    n = len(mu)
    w = cp.Variable(n)
    constraints = [cp.sum(w) == 1, w >= 0,
                   cp.quad_form(w, Sigma) <= vol_max ** 2]
    if btc_cap is not None and tickers and "BTC-USD" in tickers:
        idx = tickers.index("BTC-USD")
        constraints.append(w[idx] <= btc_cap)    # 行 A
    prob = cp.Problem(cp.Maximize(mu @ w), constraints)
    ...
```

**行 A** — 这里的 BTC 约束写法与 `max_sharpe()` 中不同：直接约束 `w[btc_idx] <= btc_cap`，而不是在变换空间约束 `y[btc_idx] <= btc_cap * sum(y)`。

原因：此函数的优化变量 `w` 本身就是实际权重（不经过 Markowitz-Tobin 变换），所以可以直接约束权重值。`max_sharpe()` 用的是变换变量 `y`，需要通过比例约束间接限制权重。

---

## 8. `min_cvar()` — CVaR 最小化（面向用户版）

```python
def min_cvar(returns_daily: pd.DataFrame, Sigma: np.ndarray,
             alpha: float = 0.05,
             btc_cap: Optional[float] = None,
             tickers: Optional[list[str]] = None) -> Optional[np.ndarray]:
    R = returns_daily.values   # shape (T, n)
    T, n = R.shape
    w = cp.Variable(n)
    z = cp.Variable()
    s = cp.Variable(T)

    cvar = z + (1.0 / (alpha * T)) * cp.sum(s)     # 行 A
    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        s >= 0,
        s >= -(R @ w) - z,                          # 行 B
    ]
    if btc_cap is not None and tickers and "BTC-USD" in tickers:
        idx = tickers.index("BTC-USD")
        constraints.append(w[idx] <= btc_cap)       # 行 C
    prob = cp.Problem(cp.Minimize(cvar), constraints)  # 行 D
    ...
```

与 `optimization.py` 中的 `min_vol_cvar_constrained()` 相比，有两点不同：

| 对比项 | optimization.py | app.py |
|--------|-----------------|--------|
| 优化目标 | 最小化**方差**，CVaR 作为约束 | 直接最小化 **CVaR**（行 D） |
| BTC 约束 | 无 | 可选上限（行 C） |

**行 A** — CVaR 的 Rockafellar-Uryasev 公式（同 `optimization.py`，详见 04 文档）。

**行 B** — `-(R @ w) - z`：`R @ w` 是 T 维组合日收益向量（正数=盈利），取负号变为损失，减去 VaR 阈值 `z`。当损失超过 VaR 时，`s` 捕捉超额部分；当未超过时，`s >= 0` 的约束使 `s = 0`。

**行 D** — 直接 `cp.Minimize(cvar)` 表示目标本身就是 CVaR，而 `optimization.py` 是把 CVaR 作为不等式约束。两种用法对应不同决策需求：前者找"CVaR 最小的组合"，后者找"CVaR 不超过某阈值时收益最大的组合"。

> **`st.spinner()` 的使用**（在调用侧）：CVaR 优化问题规模较大（T≈2800 行 × n 列，加上 T 个辅助变量 s），求解约需 5–10 秒，因此调用处包了 `with st.spinner("Running CVaR optimisation..."):`，向用户显示等待动画。

---

## 9. `compute_cvar()` — 历史 CVaR 计算（KPI 展示用）

```python
def compute_cvar(returns_daily: pd.DataFrame, w: np.ndarray,
                 alpha: float = 0.05) -> float:
    port_ret = returns_daily.fillna(0).values @ w       # 行 A
    var = np.percentile(port_ret, alpha * 100)          # 行 B
    return float(-port_ret[port_ret <= var].mean())     # 行 C
```

这是一个**事后计算**函数，给定已知权重 `w`，从历史数据中计算实际的 CVaR（而非优化过程中的近似值）。

| 标记 | 说明 |
|------|------|
| 行 A | `returns_daily.values @ w`：矩阵乘法，得到每天组合的日收益率序列（一维数组） |
| 行 B | `np.percentile(port_ret, 5)` = 历史第 5 百分位数 ≈ VaR(95%)，即"只有 5% 的天数比这个更差"。注意 `alpha=0.05`，`alpha*100=5` |
| 行 C | `port_ret[port_ret <= var]` 选出所有日收益率 ≤ VaR 的天数（最差的 5% 天）；`.mean()` 取均值；取负号将负收益（亏损）转为正数表示损失量 |

> **CVaR 的直觉**：如果 CVaR(95%) = 1.8%，意思是"在最差的 5% 交易日里，平均每天损失 1.8%"。这是对极端风险的衡量，比单纯的波动率更能捕捉尾部风险（BTC 的厚尾分布使 CVaR 尤为重要）。

---

## 10. `portfolio_metrics()` — 汇总绩效指标

```python
def portfolio_metrics(w, mu, Sigma, returns_daily: pd.DataFrame,
                      rf=RISK_FREE_RATE) -> dict:
    ret  = float(mu @ w)
    vol  = float(np.sqrt(w @ Sigma @ w))
    cvar = compute_cvar(returns_daily, w)          # 行 A
    return {"Return": ret, "Volatility": vol, "CVaR_95": cvar,
            "Sharpe": (ret - rf) / vol if vol > 0 else 0.0}
```

**行 A** — 相比 `optimization.py` 的 `portfolio_metrics()`，此版本新增了 `CVaR_95` 指标，调用 `compute_cvar()` 基于历史数据计算。KPI 展示区的"⚠️ CVaR (95%)"指标来源于此。

---

## 11. `efficient_frontier()` — 有效前沿（含 BTC 上限选项）

```python
def efficient_frontier(mu, Sigma, n=60,
                       btc_cap=None, tickers=None) -> tuple[list, list]:
    targets = np.linspace(mu.min() * 1.01, mu.max() * 0.99, n)
    vols, rets = [], []
    for t in targets:
        n_a = len(mu)
        w = cp.Variable(n_a)
        constraints = [cp.sum(w) == 1, w >= 0, mu @ w >= t]
        if btc_cap is not None and tickers and "BTC-USD" in tickers:
            idx = tickers.index("BTC-USD")
            constraints.append(w[idx] <= btc_cap)           # 行 A
        prob = cp.Problem(cp.Minimize(cp.quad_form(w, Sigma)), constraints)
        prob.solve(solver=cp.CLARABEL, verbose=False)
        if prob.status in ("optimal", "optimal_inaccurate") and w.value is not None:
            vols.append(float(np.sqrt(w.value @ Sigma @ w.value)) * 100)  # 行 B
            rets.append(float(mu @ w.value) * 100)
    return vols, rets
```

| 标记 | 说明 |
|------|------|
| 行 A | 有效前沿的每个点也加入 BTC 上限约束，确保前沿与最优点使用**相同的约束集合**，视觉上最优点位于前沿曲线上（而非曲线外） |
| 行 B | `* 100` 转换为百分比，Plotly 坐标轴直接显示 `25%` 等数值 |

与 `optimization.py` 的区别：此函数在每次循环内部直接构建 cvxpy 问题（而非调用独立的 `min_vol_target_return()` 函数），是为了方便在循环内动态添加 `btc_cap` 约束。

---

## 12. `backtest_nav()` — 简单买入持有回测

```python
def backtest_nav(returns: pd.DataFrame, tickers: list[str],
                 weights: np.ndarray) -> pd.Series:
    r    = returns[tickers].dropna()              # 行 A
    port = (r.fillna(0) @ weights)               # 行 B
    return (1 + port).cumprod()                  # 行 C
```

| 标记 | 说明 |
|------|------|
| 行 A | 截取所选资产的收益率，`dropna()` 从所有资产都有数据的起点开始（公共日期区间） |
| 行 B | 组合日收益率 = Σ(权重 × 资产日收益率)，`fillna(0)` 处理节假日缺失值 |
| 行 C | 累积净值：`NAV_t = Π(1 + r_i)`，从 $1 起始 |

> ⚠️ **重要警告**（代码末尾也有 `st.caption()` 提示）：这是**样本内回测**，权重使用了全部历史数据优化的结果，存在过拟合，不代表真实投资表现。与 `walk_forward.py` 的样本外回测形成对比。

注意：这里传入的是 `returns_all`（全部历史数据，从 2010 年起），而不是经过 `start_date` 过滤的 `returns`，所以净值曲线从每个资产数据可用的最早时间开始，展示最长历史视图。

---

## 13. 页面配置与全局设置

```python
st.set_page_config(page_title="Bitcoin Portfolio Optimizer",
                   page_icon="📊", layout="wide")   # 行 A

st.title("📊 Bitcoin Portfolio Optimizer")
st.caption("MFFinTech Summer Camp 2026 · Based on Briere et al. (2015), ...")

returns_all = load_returns()                          # 行 B
```

| 标记 | 说明 |
|------|------|
| 行 A | `st.set_page_config()` **必须是脚本中第一个 Streamlit 调用**（在任何其他 `st.xxx()` 之前）。`layout="wide"` 使页面使用浏览器全宽，而非默认的居中窄列布局 |
| 行 B | 在侧边栏和主区域之前加载数据，使后续所有组件都能访问 `returns_all`。`@st.cache_data` 确保重复渲染不会重复读文件 |

---

## 14. 侧边栏（Sidebar）— 5 组控件

```python
with st.sidebar:                      # 行 A
    st.header("⚙️ Portfolio Settings")
```

**行 A** — `with st.sidebar:` 是 Streamlit 的 context manager，块内所有 `st.xxx()` 调用渲染到左侧边栏而非主区域。

### 控件组 1：资产选择

```python
    selected = []
    for ticker, meta in ASSET_META.items():
        default = ticker in ["SPY", "GLD", "TLT", "BTC-USD"]    # 行 A
        if st.checkbox(f"{meta['label']}  [{meta['class']}]",
                       value=default, key=ticker):               # 行 B
            selected.append(ticker)

    if len(selected) < 2:
        st.warning("Please select at least 2 assets.")
        st.stop()                                                 # 行 C
```

| 标记 | 说明 |
|------|------|
| 行 A | 默认勾选 SPY、GLD、TLT、BTC-USD（4 种），VEU 和 QAI 默认不勾选。这对应论文中的核心资产组合 |
| 行 B | `st.checkbox()` 返回布尔值（用户是否勾选）；`key=ticker` 给每个 checkbox 唯一标识，避免 Streamlit 的组件状态混淆 |
| 行 C | `st.stop()` 立即停止脚本执行（类似 `sys.exit()`），后续所有代码不再运行。此处用于当用户选择资产少于 2 个时，阻止进入优化计算（优化需要至少 2 个资产） |

### 控件组 2：日期范围

```python
    min_date = returns_all[selected].dropna().index[0].date()    # 行 A
    max_date = returns_all.index[-1].date()
    start_yr = st.slider("Start Year", 2014, 2023, 2017)        # 行 B
    start_date = pd.Timestamp(f"{start_yr}-01-01")              # 行 C
```

| 标记 | 说明 |
|------|------|
| 行 A | 动态计算当前所选资产的最早公共数据日期（会随资产选择变化）。若选了 BTC，最早只能到 2014 年 |
| 行 B | `st.slider(label, min, max, default)`：整数滑块，范围 2014–2023，默认 2017（呼应 2017 年是 BTC Beta 变化的分界点）。返回用户当前拖动到的整数值 |
| 行 C | 将年份整数转为 `pd.Timestamp`，格式为 `"YYYY-01-01"`，用于后续 `.loc[start_date:]` 切片 |

### 控件组 3：优化目标

```python
    goal = st.radio("Objective", [
        "Maximize Sharpe Ratio",
        "Maximize Return (Vol constrained)",
        "Minimize CVaR — 95% (Kajtazi & Moro 2019)",
    ])

    vol_limit  = None
    cvar_alpha = 0.05
    if goal == "Maximize Return (Vol constrained)":
        vol_limit = st.slider("Max Annualised Volatility (%)", 5, 40, 12) / 100   # 行 A
    elif "CVaR" in goal:
        cvar_alpha = st.slider("CVaR confidence level (%)", 90, 99, 95) / 100     # 行 B
        st.caption("Minimises Expected Shortfall...")
```

| 标记 | 说明 |
|------|------|
| `st.radio()` | 单选按钮组，用户只能选一个目标。返回当前选中的字符串 |
| 行 A | 只有选了波动率约束策略时才显示此滑块（条件渲染），用 `/ 100` 转为小数（12 → 0.12） |
| 行 B | CVaR 置信水平滑块，范围 90%–99%，默认 95%。`/ 100` 转为 alpha 值：`95% → cvar_alpha = 0.95`，注意后续传入 `min_cvar()` 时用的是 `alpha = 1 - cvar_alpha = 0.05`（CVaR 的 α 是尾部比例，非置信水平） |

### 控件组 4：BTC 约束

```python
    use_btc_cap = st.checkbox("Apply BTC allocation cap", value=True,
                              help="Briere et al. (2015) recommend ≤5–10%")   # 行 A
    btc_cap = None
    if use_btc_cap and "BTC-USD" in selected:
        btc_cap = st.slider("Max BTC weight (%)", 1, 30, 10) / 100            # 行 B
```

| 标记 | 说明 |
|------|------|
| 行 A | `help=` 参数在控件旁显示一个 ❓ 图标，鼠标悬停时弹出提示文字，此处引用了 Briere et al. (2015) 的建议作为依据 |
| 行 B | 只有当：① 用户勾选了上限约束，且 ② BTC 在已选资产中，才显示此滑块。范围 1%–30%，默认 10% |

### 控件组 5：协方差估计器

```python
    use_lw = st.checkbox("Ledoit-Wolf shrinkage", value=True,
                         help="Reduces estimation error (Ledoit & Wolf 2004)")

    rf = st.number_input("Risk-Free Rate (%)", value=5.0, step=0.5) / 100   # 行 A
```

**行 A** — `st.number_input()` 显示数字输入框，`step=0.5` 表示每次点击 +/- 按钮增减 0.5%。用户也可以直接输入数值。`/ 100` 将百分比转为小数（5.0 → 0.05）。

---

## 15. 核心计算区

```python
returns = returns_all[selected].loc[start_date:].dropna()    # 行 A

if len(returns) < 60:
    st.error("Not enough data in this date range. Please widen the window.")
    st.stop()                                                  # 行 B

mu, Sigma, tickers = build_inputs(returns, shrink=use_lw)    # 行 C

if goal == "Maximize Sharpe Ratio":
    weights = max_sharpe(mu, Sigma, rf=rf, btc_cap=btc_cap, tickers=tickers)
elif "CVaR" in goal:
    with st.spinner("Running CVaR optimisation (may take ~10s)..."):
        weights = min_cvar(returns, Sigma, alpha=1 - cvar_alpha,   # 行 D
                           btc_cap=btc_cap, tickers=tickers)
else:
    weights = max_ret_vol_cap(mu, Sigma, vol_max=vol_limit,
                              btc_cap=btc_cap, tickers=tickers)

if weights is None:
    st.error("Optimisation failed — try relaxing constraints.")
    st.stop()

metrics = portfolio_metrics(weights, mu, Sigma, returns, rf=rf)
```

| 标记 | 说明 |
|------|------|
| 行 A | 三步过滤：① 只取用户选中的资产列；② 从用户指定的起始年份截断；③ `dropna()` 进一步对齐到公共数据区间。`returns` 是后续所有计算的基础数据 |
| 行 B | 样本量不足 60 天时无法进行有意义的优化（协方差矩阵估计会极度不稳定）。`st.error()` 显示红色错误框，`st.stop()` 阻止继续执行 |
| 行 C | 传入 `shrink=use_lw`，将用户的 checkbox 选择传递给 `build_inputs()` |
| 行 D | `alpha=1 - cvar_alpha`：CVaR 函数的 `alpha` 参数是**尾部比例**（0.05 = 最差 5% 的情景），而用户看到的是置信水平（95%），转换关系是 `1 - 0.95 = 0.05` |

---

## 16. KPI 指标行

```python
st.subheader("Optimal Portfolio")
c1, c2, c3, c4, c5 = st.columns(5)             # 行 A
c1.metric("📈 Ann. Return",    f"{metrics['Return']:.1%}")
c2.metric("📉 Ann. Volatility", f"{metrics['Volatility']:.1%}")
c3.metric("⚡ Sharpe Ratio",   f"{metrics['Sharpe']:.2f}")
c4.metric("⚠️ CVaR (95%)",    f"{metrics['CVaR_95']:.2%}",
          help="Daily Expected Shortfall — avg loss in worst 5% of days")
if "BTC-USD" in tickers:
    btc_w = weights[tickers.index("BTC-USD")]   # 行 B
    c5.metric("₿ BTC Allocation", f"{btc_w:.1%}")
```

| 标记 | 说明 |
|------|------|
| 行 A | `st.columns(5)` 将页面水平分为 5 等分，返回 5 个列对象。每个列对象上调用 `metric()` 即在该列位置渲染一个 KPI 卡片 |
| `st.metric()` | Streamlit 的指标卡片组件，显示标题 + 大字数值。支持可选的 `delta` 参数显示与上期对比的变化量（此处未使用） |
| 行 B | `tickers.index("BTC-USD")` 找到 BTC 在权重数组中的索引，取对应权重。只有当前选中资产中有 BTC 时才显示第 5 列 |

---

## 17. 标签页 Tab1 — 权重展示

```python
tab1, tab2, tab3, tab4 = st.tabs([
    "🥧 Weights", "📈 Efficient Frontier", "📊 Asset Stats", "📉 Backtest NAV"
])

with tab1:
    labels  = [ASSET_META[t]["label"] for t in tickers]
    nonzero = [(l, w) for l, w in zip(labels, weights) if w > 0.002]  # 行 A
    if nonzero:
        ls, ws = zip(*nonzero)
        fig = go.Figure(go.Pie(labels=ls, values=ws, hole=0.35,        # 行 B
                               textinfo="label+percent"))
        fig.update_layout(title="Optimal Portfolio Weights",
                          height=420, margin=dict(t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)                 # 行 C

    weight_df = pd.DataFrame({
        "Asset": ..., "Ticker": tickers, "Weight": [f"{w:.1%}" for w in weights],
    })
    st.dataframe(weight_df, use_container_width=True, hide_index=True) # 行 D
```

| 标记 | 说明 |
|------|------|
| `st.tabs()` | 创建标签页，返回对应数量的 tab 对象。`with tab1:` 内的内容渲染到第一个标签页 |
| 行 A | 过滤权重 < 0.2% 的资产（阈值比 matplotlib 版的 0.5% 更低，因为交互图可以 hover 查看细节） |
| 行 B | `go.Pie(hole=0.35)` 创建**甜甜圈图**（中间有空洞，`hole=0.35` 表示空洞半径为整体半径的 35%）；`textinfo="label+percent"` 显示名称和百分比标签 |
| 行 C | `st.plotly_chart(fig, use_container_width=True)` 渲染 Plotly 交互图，`use_container_width=True` 使图表宽度自适应页面宽度 |
| 行 D | `st.dataframe()` 渲染可排序、可滚动的交互式表格；`hide_index=True` 隐藏行号索引 |

---

## 18. 标签页 Tab2 — 有效前沿

```python
with tab2:
    with st.spinner("Computing efficient frontier..."):
        vols_f, rets_f = efficient_frontier(mu, Sigma, btc_cap=btc_cap, tickers=tickers)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=vols_f, y=rets_f, mode="lines",
                             name="Efficient Frontier",
                             line=dict(color="#1565C0", width=2)))           # 行 A
    opt_v = metrics["Volatility"] * 100
    opt_r = metrics["Return"]     * 100
    fig.add_trace(go.Scatter(x=[opt_v], y=[opt_r], mode="markers",
                             name="Optimal Portfolio",
                             marker=dict(color="red", size=12, symbol="star")))  # 行 B
    for i, t in enumerate(tickers):
        a_vol = np.sqrt(Sigma[i, i]) * 100
        a_ret = mu[i] * 100
        fig.add_trace(go.Scatter(x=[a_vol], y=[a_ret], mode="markers+text",
                                 text=[ASSET_META[t]["label"]],
                                 textposition="top right",
                                 marker=dict(size=8), showlegend=False))     # 行 C
    if vol_limit:
        fig.add_vline(x=vol_limit * 100, line_dash="dash",
                      line_color="orange",
                      annotation_text=f"Vol limit {vol_limit:.0%}")          # 行 D
```

| 标记 | 说明 |
|------|------|
| 行 A | `go.Scatter(mode="lines")` 仅画线（无点标记），构成有效前沿曲线 |
| 行 B | `mode="markers"` 仅画点（无线），在有效前沿上标出当前最优组合的位置；`symbol="star"` 使用星形标记 |
| 行 C | `mode="markers+text"` 同时画点和文字标签；`showlegend=False` 不在图例中显示这些资产散点（避免图例过长） |
| 行 D | `fig.add_vline()` 仅在用户选择了波动率约束策略时才显示，垂直虚线标出约束边界，`annotation_text` 在线旁显示注释文字 |

---

## 19. 标签页 Tab3 — 资产统计

```python
with tab3:
    rows = []
    for i, t in enumerate(tickers):
        n   = BTC_ANNUAL_DAYS if t == "BTC-USD" else EQ_ANNUAL_DAYS
        s   = returns[t].dropna()
        ann_r = s.mean() * n
        ann_v = s.std() * np.sqrt(n)
        sr    = (ann_r - rf) / ann_v if ann_v > 0 else 0
        cum   = (1 + s).cumprod()
        mdd   = ((cum - cum.cummax()) / cum.cummax()).min()
        rows.append({...})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)  # 行 A

    corr = returns.rename(columns={t: ASSET_META[t]["label"] for t in tickers}).corr()  # 行 B
    fig  = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdYlGn",            # 行 C
                     zmin=-1, zmax=1, title="Correlation Matrix", height=420)
    st.plotly_chart(fig, use_container_width=True)
```

| 标记 | 说明 |
|------|------|
| 行 A | 统计指标基于用户过滤后的 `returns`（从 `start_date` 起的数据），而非全历史数据，所以同一资产的数字会随用户修改起始年份而变化 |
| 行 B | `returns.rename(columns=...)` 将 ticker 代码替换为完整名称（用于相关矩阵的标签），字典推导式动态生成映射 |
| 行 C | `px.imshow()` 是 Plotly Express 的高层 API，一行生成交互式热力图；`text_auto=".2f"` 在格中自动显示 2 位小数；`color_continuous_scale="RdYlGn"` 红-绿色阶（与 `asset_stats.py` 的 seaborn 版相同配色） |

---

## 20. 标签页 Tab4 — 历史净值回测

```python
with tab4:
    nav = backtest_nav(returns_all, tickers, weights)          # 行 A
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=nav.index, y=nav.values, mode="lines",
                             name="Optimal Portfolio",
                             line=dict(color="#1565C0", width=2)))

    if "SPY" in returns_all.columns and "TLT" in returns_all.columns:
        bm_ret = returns_all[["SPY", "TLT"]].loc[nav.index].fillna(0)  # 行 B
        bm_nav = (1 + bm_ret @ np.array([0.6, 0.4])).cumprod()         # 行 C
        fig.add_trace(go.Scatter(x=bm_nav.index, y=bm_nav.values,
                                 mode="lines", name="60/40 Benchmark",
                                 line=dict(color="orange", dash="dash")))

    st.plotly_chart(fig, use_container_width=True)
    st.caption("⚠️ This is an in-sample backtest using the full historical period...")  # 行 D
```

| 标记 | 说明 |
|------|------|
| 行 A | 传入 `returns_all`（全部历史数据），而非 `returns`（过滤后的数据），净值曲线从资产数据可用的最早日期起始，展示最长历史视图 |
| 行 B | `returns_all[["SPY","TLT"]].loc[nav.index]`：用 `nav.index`（最优组合的日期范围）对基准数据进行对齐，确保两条曲线的时间轴完全一致 |
| 行 C | 60/40 基准净值：固定权重 `[0.6, 0.4]` 做矩阵乘法，得到每日组合收益率，再累乘为净值。这与 `walk_forward.py` 中的 60/40 基准计算方式完全相同 |
| 行 D | `st.caption()` 显示小字注释，主动提示用户这是样本内回测，避免误解 |

---

## 21. 整体数据流与 UI 交互关系

```
用户操作侧边栏控件
       ↓
Streamlit 重新执行整个脚本
       ↓
返回 returns_all（来自 @st.cache_data，不重新读文件）
       ↓
returns = returns_all[selected].loc[start_date:].dropna()   ← 侧边栏参数
       ↓
mu, Sigma = build_inputs(returns, shrink=use_lw)            ← Ledoit-Wolf 选项
       ↓
weights = max_sharpe/max_ret_vol_cap/min_cvar(              ← 优化目标 + BTC 上限
              mu, Sigma, btc_cap=btc_cap, ...)
       ↓
metrics = portfolio_metrics(weights, mu, Sigma, returns)
       ↓
渲染 KPI + 四个标签页（全部使用同一组 weights 和 metrics）
```

---

## 22. 与 analysis/ 脚本的对比

| 功能 | analysis/ | dashboard/app.py |
|------|-----------|-----------------|
| 绘图库 | matplotlib（静态 PNG） | Plotly（交互式 HTML） |
| 执行方式 | 命令行一次性运行 | Web 服务器持续运行，响应用户交互 |
| BTC 上限约束 | 仅 walk_forward.py 支持 | 所有三种优化策略均支持 |
| CVaR 用途 | optimization.py：作为约束 | app.py：作为优化目标 + KPI 展示 |
| Ledoit-Wolf | walk_forward.py：可选 | app.py：默认开启，可关闭 |
| 无风险利率 | 固定常量 0.05 | 用户可调整（`st.number_input`） |
| 有效前沿 | 不含 BTC 上限约束 | 与最优点保持相同约束集 |

---

## 23. 输出

仪表盘不产生文件输出，所有结果实时渲染在浏览器中。若需要导出，Plotly 图表右上角有内置的"下载为 PNG"按钮，`st.dataframe()` 支持用户手动复制表格数据。

---

*前置依赖：必须先运行 `download_data.py` 生成 `data/returns.csv`。启动命令：`python -m streamlit run dashboard/app.py`*
