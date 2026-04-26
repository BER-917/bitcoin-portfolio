# download_data.py — 逐行代码说明

> **功能定位**：项目第一阶段。从 Yahoo Finance 下载 6 种资产的历史价格数据，清洗后计算日收益率，输出两个 CSV 文件供后续所有脚本使用。

---

## 1. 模块导入

```python
import yfinance as yf
import pandas as pd
from pathlib import Path
```

| 行 | 说明 |
|----|------|
| `import yfinance as yf` | Yahoo Finance 非官方 Python 客户端，封装了 HTTP 请求与响应解析，`yf.download()` 是核心接口 |
| `import pandas as pd` | 数据处理核心库，所有时间序列和表格操作均依赖 DataFrame/Series |
| `from pathlib import Path` | 面向对象的路径操作，比字符串拼接更安全，跨平台兼容（Windows/Mac/Linux 均使用 `/` 操作符） |

---

## 2. 路径与常量

```python
DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)
```

| 行 | 说明 |
|----|------|
| `Path(__file__)` | `__file__` 是当前脚本的绝对路径（如 `D:/香港大学/bitcoin_portfolio/analysis/download_data.py`） |
| `.parent` | 取上一级目录 → `analysis/` |
| `.parent.parent` | 再上一级 → `bitcoin_portfolio/` |
| `/ "data"` | Path 对象重载了 `/` 运算符，等价于 `os.path.join()` → `bitcoin_portfolio/data/` |
| `DATA_DIR.mkdir(exist_ok=True)` | 如果 `data/` 目录不存在则创建；`exist_ok=True` 表示目录已存在时不报错 |

```python
TICKERS = {
    "SPY":     "US Large Cap Equity",
    "GLD":     "Gold",
    "TLT":     "US Long-Term Treasury",
    "VEU":     "International Equity (ex-US)",
    "BTC-USD": "Bitcoin",
    "QAI":     "Hedge Fund Replication ETF",
}
```

字典的 key 是 Yahoo Finance 的 ticker symbol（代码），value 是人类可读的描述。只有 key 会被传入下载函数，value 仅作文档注释用途，代码中不再引用。

```python
START_DATE = "2010-01-01"
TRADING_DAYS = {"BTC-USD": 365, "default": 252}
```

| 行 | 说明 |
|----|------|
| `START_DATE` | 数据拉取起点。BTC 在 Yahoo 上实际最早只有 2014-09-17，2010–2014 的 BTC 列会是 NaN |
| `TRADING_DAYS` | 年化天数字典：BTC 全年 365 天无休交易；传统股票/ETF 一年约 252 个交易日（扣除周末和节假日）。后续脚本 `asset_stats.py` 等会读取此区别用于年化计算 |

---

## 3. `download_prices()` — 批量下载价格

```python
def download_prices(tickers: dict, start: str) -> pd.DataFrame:
    print(f"Downloading data from {start} to today...")
    raw = yf.download(
        list(tickers.keys()),   # 行 A
        start=start,            # 行 B
        auto_adjust=True,       # 行 C
        progress=True,          # 行 D
    )["Close"]                  # 行 E
    raw.columns.name = None     # 行 F
    return raw
```

| 标记 | 说明 |
|------|------|
| 行 A | `list(tickers.keys())` 把字典 key 转成列表，传入 `["SPY","GLD","TLT","VEU","BTC-USD","QAI"]` |
| 行 B | `start` 参数指定拉取起始日期，结束日期默认为今天 |
| 行 C | `auto_adjust=True`：yfinance 自动使用**复权价格**（Adjusted Close），消除股息、拆股等公司行为的影响，确保收益率连续可比 |
| 行 D | `progress=True`：在终端显示下载进度条（tqdm） |
| 行 E | `yf.download()` 返回多层列索引 DataFrame（外层是字段如 Open/High/Close，内层是 ticker）；`["Close"]` 只取收盘价，结果变为单层列索引，列名即 ticker |
| 行 F | 批量下载时 `columns.name` 会被设置为 `"Ticker"`，此行将其清除，避免后续 `to_csv()` 时写入多余列名 |

---

## 4. `clean_prices()` — 数据清洗

```python
def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    prices = prices.ffill()
    prices = prices.dropna(how="all")
    return prices
```

| 行 | 说明 |
|----|------|
| `prices.ffill()` | **前向填充**（Forward Fill）：用前一个有效值填充 NaN。对于传统 ETF，周末/节假日没有价格，Yahoo 已经用前一交易日价格填充，但作为保险措施再执行一次。注意：**不对 BTC 早期（2010–2014）的 NaN 做填充**，因为那些行的所有列都已有股票价格，BTC 列仍是 NaN（没有前值可填） |
| `prices.dropna(how="all")` | 删除**所有列均为 NaN** 的行。`how="all"` 是关键：如果用 `how="any"`，2010–2014 年 BTC 列有 NaN 的所有行都会被删除，导致丢失 4 年传统资产数据。`how="all"` 只删除完全空白行，保留只有部分 NaN 的行 |

---

## 5. `compute_returns()` — 计算日收益率

```python
def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna(how="all")
```

| 部分 | 说明 |
|------|------|
| `prices.pct_change()` | 计算逐日百分比变化：`r_t = (P_t - P_{t-1}) / P_{t-1}`。第一行因没有前一日价格，结果为 NaN |
| `.dropna(how="all")` | 删掉第一行（全 NaN），原因同上，不删除有部分数据的行 |

> **为什么用简单收益率而不是对数收益率？**  
> 简单收益率 `r = ΔP/P` 在组合层面满足**加法性**：组合收益 = Σ(权重 × 各资产简单收益)，这对后续 Markowitz 优化至关重要。对数收益率 `ln(P_t/P_{t-1})` 在时间序列上满足加法性，但不满足跨资产加法性。

---

## 6. `print_summary()` — 打印数据概览

```python
def print_summary(prices: pd.DataFrame, returns: pd.DataFrame) -> None:
    print(f"Date range : {prices.index[0].date()} → {prices.index[-1].date()}")
    print(f"Total rows : {len(prices)}\n")
    for col in prices.columns:
        valid = prices[col].dropna()
        missing = prices[col].isna().sum()
        print(f"  {col:<10} start={valid.index[0].date()}  rows={len(valid)}  missing={missing}")
```

| 行 | 说明 |
|----|------|
| `prices.index[0].date()` | `index[0]` 是 pandas Timestamp，`.date()` 转为 `datetime.date` 对象，`print` 时显示为 `YYYY-MM-DD` |
| `f"  {col:<10}"` | f-string 格式化：`:<10` 表示左对齐、最少占 10 个字符，使列对齐 |
| `valid = prices[col].dropna()` | 提取该列非空值，再取 `.index[0]` 就是该资产数据的实际开始日期 |
| `missing = prices[col].isna().sum()` | 统计缺失值数量：BTC 2014 年前约 1600 行为 NaN，输出时可验证 |

---

## 7. `main()` — 主流程

```python
def main():
    prices  = download_prices(TICKERS, START_DATE)  # 步骤1
    prices  = clean_prices(prices)                  # 步骤2
    returns = compute_returns(prices)               # 步骤3

    prices.to_csv(DATA_DIR / "prices.csv")          # 步骤4
    returns.to_csv(DATA_DIR / "returns.csv")        # 步骤5

    print_summary(prices, returns)                  # 步骤6
```

| 步骤 | 说明 |
|------|------|
| 1 | 调用 yfinance 下载原始价格 |
| 2 | 前向填充 + 删全空行 |
| 3 | 计算日收益率 |
| 4 | `to_csv()` 会将 DataFrame 的 DatetimeIndex 写入第一列（默认列名 `Date`），后续脚本用 `index_col=0, parse_dates=True` 读回 |
| 5 | 同上，收益率同样带日期索引存储 |
| 6 | 控制台打印数据质量报告，便于人工检查 |

```python
if __name__ == "__main__":
    main()
```

Python 惯用法：只有直接运行此脚本时才执行 `main()`；作为模块被 `import` 时不自动执行。

---

## 8. 输出文件

| 文件 | 格式 | 内容 |
|------|------|------|
| `data/prices.csv` | 日期×资产，复权收盘价 | 约 3700 行 × 6 列，2010–2026 |
| `data/returns.csv` | 日期×资产，日收益率（小数） | 比 prices 少 1 行（第一行无法计算） |

---

*脚本执行顺序：此文件是整个项目的入口，必须第一个运行。*
