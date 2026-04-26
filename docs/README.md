# bitcoin_portfolio — 代码文档索引

本目录包含所有 Python 脚本的逐行说明文档，按执行顺序排列。

| 文档 | 对应脚本 | 功能 |
|------|---------|------|
| [01_download_data.md](01_download_data.md) | `analysis/download_data.py` | 从 Yahoo Finance 下载 6 种资产价格，计算日收益率 |
| [02_asset_stats.md](02_asset_stats.md) | `analysis/asset_stats.py` | 计算年化统计指标、相关矩阵、累计收益曲线 |
| [03_bitcoin_analysis.md](03_bitcoin_analysis.md) | `analysis/bitcoin_analysis.py` | BTC Beta 分期分析 + 滚动 1 年统计 |
| [04_optimization.md](04_optimization.md) | `analysis/optimization.py` | 全样本 Markowitz 优化（最大夏普 / 波动率约束 / CVaR 约束） |
| [05_walk_forward.md](05_walk_forward.md) | `analysis/walk_forward.py` | Walk-Forward 样本外回测（含 Ledoit-Wolf 收缩 + BTC 上限） |
| [06_dashboard_app.md](06_dashboard_app.md) | `dashboard/app.py` | Streamlit 交互仪表盘（侧边栏控件 + Plotly 图表 + 四标签页） |
| [07_literature_review.md](07_literature_review.md) | — | 文献综述：BTC组合配置学术文献系统回顾 + MA Abstract |

## 脚本执行顺序

```
download_data.py  →  asset_stats.py      ─┐
                  →  bitcoin_analysis.py  ─┤→  optimization.py  →  walk_forward.py
                  →  dashboard/app.py    ─┘   （需先启动 streamlit）
```

所有脚本均依赖 `download_data.py` 输出的 `data/returns.csv`。
