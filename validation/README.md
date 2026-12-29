# 沪深 300 窗口验证研究｜三个种子下的九次选模

[返回周度排序主项目](../README.md) · [历史训练目标](../code/src/transformer_tuning/train.py) · [历史配置](../code/src/transformer_tuning/config.py)

20 日窗口平均最佳验证分为 **0.029477**，三个种子中有两个领先。40 日和 60 日的均值分别为 0.024462、0.014639。种子 2024 下，40 日比 20 日高 0.009887。

这些文件来自 `New/model/多阶段模型`。表中每项链接到当时保存的 `final_score.txt`。取值是各次训练以 `submission_score` 选出的最佳验证分。各窗口配置还存在收益裁剪等差异，不能仅按窗口长度解释分差。

| 窗口 | 种子 42 | 种子 2024 | 种子 3407 |
|---|---:|---:|---:|
| 20 日 | [0.040093](records/window_20/seed_42/final_score.txt) | [0.018278](records/window_20/seed_2024/final_score.txt) | [0.030060](records/window_20/seed_3407/final_score.txt) |
| 40 日 | [0.029815](records/window_40/seed_42/final_score.txt) | [0.028165](records/window_40/seed_2024/final_score.txt) | [0.015407](records/window_40/seed_3407/final_score.txt) |
| 60 日 | [0.027742](records/window_60/seed_42/final_score.txt) | [0.002765](records/window_60/seed_2024/final_score.txt) | [0.013409](records/window_60/seed_3407/final_score.txt) |

## 如何解读

- [训练脚本](../code/src/transformer_tuning/train.py) 的 `calculate_ranking_metrics` 对预测前 k 名的目标值求和，跨样本取均值后除以 k。各次训练保留最佳轮次，分数包含选模偏差。
- 对每行计算最大值减最小值，20、40、60 日组依次为 0.021815、0.014408、0.024977。三个种子不足以判断未来稳定性。
- 这些记录来自个人历史实验。默认开发版和团队提交需各自独立评估。主项目的[快速开始](../README.md)可以离线复算均值。
