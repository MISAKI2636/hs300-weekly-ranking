# 历史窗口与随机种子

这些文件来自 `New/model/多阶段模型`。表中每项链接到当时保存的 `final_score.txt`。取值是各次训练以 `submission_score` 选出的最佳验证分。各窗口配置还存在收益裁剪等差异，不能仅按窗口长度解释分差。

| 窗口 | 种子 42 | 种子 2024 | 种子 3407 |
|---|---:|---:|---:|
| 20 日 | [0.040093](records/window_20/seed_42/final_score.txt) | [0.018278](records/window_20/seed_2024/final_score.txt) | [0.030060](records/window_20/seed_3407/final_score.txt) |
| 40 日 | [0.029815](records/window_40/seed_42/final_score.txt) | [0.028165](records/window_40/seed_2024/final_score.txt) | [0.015407](records/window_40/seed_3407/final_score.txt) |
| 60 日 | [0.027742](records/window_60/seed_42/final_score.txt) | [0.002765](records/window_60/seed_2024/final_score.txt) | [0.013409](records/window_60/seed_3407/final_score.txt) |
