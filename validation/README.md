# 回看窗口与随机种子对照

[沪深 300 周度排序](../README.md) · [历史训练代码](../code/src/transformer_tuning/train.py#L243-L298) · [版本索引](../VERSIONS.md#version-9)

在 9 次历史实验中，20 日窗口有 2 次在同一种子下取得最高分。40 日窗口的分数集中在 0.015407 至 0.029815 之间，极差在三组中最小。每个单元格链接到训练时保存的分数和最佳轮次。

| 窗口 | 种子 42 | 种子 2024 | 种子 3407 | 均值 | 极差 |
|---|---:|---:|---:|---:|---:|
| 20 日 | [**0.040093**](records/window_20/seed_42/final_score.txt) | [0.018278](records/window_20/seed_2024/final_score.txt) | [**0.030060**](records/window_20/seed_3407/final_score.txt) | 0.029477 | 0.021815 |
| 40 日 | [0.029815](records/window_40/seed_42/final_score.txt) | [**0.028165**](records/window_40/seed_2024/final_score.txt) | [0.015407](records/window_40/seed_3407/final_score.txt) | 0.024462 | 0.014408 |
| 60 日 | [0.027742](records/window_60/seed_42/final_score.txt) | [0.002765](records/window_60/seed_2024/final_score.txt) | [0.013409](records/window_60/seed_3407/final_score.txt) | 0.014639 | 0.024977 |

## 指标与比较范围

[calculate_ranking_metrics](../code/src/transformer_tuning/train.py#L243-L298) 在每个有效样本中选出预测分最高的 5 只股票，对它们的目标值求和，再对样本取平均并除以 5，得到 `submission_score`。表中保留每次训练的最佳轮次，存在选模偏差。

这些记录来自历史调参版。各组的收益裁剪边界也会随训练样本变化，窗口长度的独立影响仍需控制变量验证。仅有三个种子，不能据此推断未来稳定性。[默认开发版](../code/src/config.py)的 60 日配置与团队提交都需要单独评估。

## 复算九份记录

在仓库根目录运行以下 Python 代码。只读取仓库内的文本文件，无需行情、网络或 GPU。最后一列统计各窗口获得同种子最高分的次数。

```python
from pathlib import Path
from statistics import mean

seeds = (42, 2024, 3407)
scores = {}
for window in (20, 40, 60):
    scores[window] = []
    for seed in seeds:
        path = Path(f"validation/records/window_{window}/seed_{seed}/final_score.txt")
        lines = path.read_text(encoding="utf-8").replace("\\n", "\n").splitlines()
        fields = dict(line.split(": ", 1) for line in lines if line)
        assert fields["Selection metric"] == "submission_score"
        scores[window].append(float(fields["Best score"]))

best = [max(column) for column in zip(*scores.values())]
for window, row in scores.items():
    wins = sum(x == y for x, y in zip(row, best))
    print(window, f"{mean(row):.6f}", f"{max(row) - min(row):.6f}", wins)
```

```text
20 0.029477 0.021815 2
40 0.024462 0.014408 1
60 0.014639 0.024977 0
```
