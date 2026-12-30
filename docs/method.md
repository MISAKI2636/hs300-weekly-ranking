# 序列建模与两阶段验证

[返回项目首页](../README.md) · [模型定义](../code/src/model.py) · [训练目标](../code/src/train.py#L203-L242) · [实验记录](../validation/README.md)

## 时间和截面上的两次聚合

[前向传播](../code/src/model.py#L124-L178)接收形状为 `[B, N, T, F]` 的张量。一个样本包含同一决策日的 N 只股票，每只股票提供 T 天、每天 F 个特征。

1. 把批次和股票维合并成 `B × N` 条序列，逐条做输入投影、位置编码和 Transformer 编码。注意力池化沿时间轴把每条序列压缩成一个向量。
2. 恢复股票维，拼接股票 ID 嵌入。跨股票注意力只在同一个样本内计算。遇到缺失股票，用负索引标记填充位，并把掩码传给注意力层。
3. 三个输出头分别产生排序分、收益估计和头部分类的 logit。训练时由[多任务损失](../code/src/train.py#L203-L242)分配监督信号。推理时，[blend_model_outputs](../code/src/predict.py) 先将各路分数转换为当日截面分位，再按权重融合。训练损失的系数和推理权重分别配置。

## CPU 前向验证

在仓库根目录用装有 PyTorch 和 NumPy 的 Python 运行。下面构造两组样本，每组预留四个股票位置。只改变填充位的输入，其他股票的三路输出应保持一致。模型使用随机初始化权重，此检查只验证张量形状和掩码行为。

```python
import sys
import torch

sys.path.insert(0, "code/src")
from config import config
from model import StockTransformer

torch.manual_seed(42)
model = StockTransformer(input_dim=8, config=config, num_stocks=4).eval()
ids = torch.tensor([[0, 1, 2, -1], [3, 1, -1, -1]])
x = torch.randn(2, 4, config["sequence_length"], 8)
with torch.inference_mode():
    before = model(x, ids, return_dict=True)
    x[ids < 0] = 100
    after = model(x, ids, return_dict=True)

for head in ("rank", "return", "top"):
    assert before[head].shape == ids.shape
    assert torch.isfinite(before[head][ids >= 0]).all()
    torch.testing.assert_close(before[head][ids >= 0], after[head][ids >= 0])
    print(head, tuple(before[head].shape))
```

三个输出的形状均为 `(2, 4)`。下游排序仍需排除填充位。

## 跨日期推理与候选筛选

[特征缓存](../code/src/improved_pipeline.py#L1264-L1395)按股票保存处理后的特征和日期索引。使用每组权重对应的缩放器归一化后，程序按决策日取出定长序列，批量生成同日股票分数。加载多组模型时，先将各自预测转为当日分位数，再按日期和股票取平均。

[候选筛选](../code/src/improved_pipeline.py#L1021-L1036)发生在二阶段打分和融合之后。默认上限为每天 150 只，因而这个上限影响最终排序范围，不能直接用来估算树模型省下的推理量。当天只有部分股票缺分时，缺分股票排在已有分数之后。整天缺分时，筛选按融合分排序。

## 时间切分与泄漏风险

[二阶段标签](../code/src/improved_pipeline.py#L349-L374)取 T+1 至 T+5 的开盘价变化，再按同一决策日计算截面分位。代码按股票移动行索引。停牌或缺行时，第五条后续记录可能落在市场日历的第五个交易日之后。

[滚动切分](../code/src/improved_pipeline.py#L454-L490)默认在训练和验证之间隔开五个交易日。[特征构造](../code/src/improved_pipeline.py#L1876-L1887)在二阶段切分前就生成了上游分数。如果上游权重见过被打分的日期，后续滚动切分仍会留下信息泄漏。现有记录缺少逐折权重和训练截止日期，无法核实所有上游分数均来自折外预测。

### 后续对照实验设计

- 逐周重训第一阶段模型和缩放器。逐行记录训练样本的最晚标签结束日、权重版本和打分日，要求标签结束日严格早于打分日。
- 固定可选股票、预测周和权重规则，用同一组折外分数依次评估第一阶段、加入树模型、再限制候选范围三种方案。
- 逐周比较配对分差、最差窗口和覆盖率。参数冻结后，在连续留出期评估一次。

## 运行条件

[项目环境](../pyproject.toml)指定 Python 3.10–3.12。使用兼容的 CUDA、PyTorch、TA-Lib，另行安装二阶段模型需要的 XGBoost 和导出 Markdown 报告需要的 tabulate。先按[行情说明](../data/README.md)准备训练文件，在独立副本的根目录运行。

```bash
python code/src/train.py
python code/src/improved_pipeline.py
```

第一条命令训练序列模型并保存权重与缩放器。第二条命令读取第一阶段产物，执行滚动验证并生成 `output/result.csv`。单独运行 [predict.py](../code/src/predict.py) 可得到第一阶段预测，两条预测路径会使用同一输出文件。

[train.sh](../train.sh) 直接进入二阶段。[test.sh](../test.sh) 传递的命令行参数没有进入 [parse_args](../code/src/improved_pipeline.py#L1998-L2040)，使用默认配置可能重新训练。回测脚本可能改写配置，赛方批量评测工具会管理临时目录。不同版本应使用独立的模型和输出目录。
