import numpy as np
import pandas as pd
import torch
import warnings
import os
warnings.filterwarnings('ignore')

from config import *
from model import ImprovedStockGRU
from utils import preprocess_test_data, generate_portfolio

def test_pipeline(test_csv_path, train_csv_path="./data/train.csv"):
    """
    简化的预测流程
    
    核心改进：
    1. 使用单阶段ImprovedStockGRU模型直接预测5日收益率
    2. 使用风险调整的组合生成策略
    3. 严格遵守比赛规则（最多5只股票，权重和≤1）
    """
    if not os.path.exists(test_csv_path):
        raise FileNotFoundError(f"找不到测试数据文件: {test_csv_path}")
    
    print("=" * 80)
    print("开始预测 - 改进的GRU模型")
    print("=" * 80)
    
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n>>> [设备] {device}")
    
    # 读取测试集
    print(f"\n>>> [数据] 读取测试数据: {test_csv_path}")
    test_df = pd.read_csv(test_csv_path)
    
    # 拼接历史数据（用于计算波动率等特征）
    if os.path.exists(train_csv_path):
        print(f">>> [数据] 读取训练数据: {train_csv_path}")
        train_df = pd.read_csv(train_csv_path)
        
        # 取每个股票在训练集中的最后VOL_WINDOW条记录
        history_df = train_df.groupby('股票代码').tail(VOL_WINDOW)
        
        # 拼接历史和测试数据
        df = pd.concat([history_df, test_df], axis=0)
        df = df.drop_duplicates(subset=['股票代码', '日期']).sort_values(['股票代码', '日期'])
        
        print(f">>> [数据] 拼接完成，总记录数: {len(df)}")
    else:
        print(">>> [警告] 未找到train.csv，仅使用test.csv（可能导致波动率计算不准确）")
        df = test_df
    
    # 数据类型转换
    cols_to_convert = list(set(FEATURES + ['涨跌幅', '开盘']))
    for col in cols_to_convert:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df = df.fillna(method='ffill').fillna(0)
    
    # 预处理测试数据
    print(f"\n>>> [预处理] 提取最新{SEQ_LEN}天的特征序列...")
    X_test, info_df = preprocess_test_data(df)
    
    print(f">>> [预处理] X_test形状: {X_test.shape}")
    print(f">>> [预处理] 待预测股票数量: {len(info_df)}")
    
    if len(X_test) == 0:
        raise ValueError(
            f"X_test为空！测试集中所有股票的历史数据均不足{SEQ_LEN}天。\n"
            "请确保test.csv中包含足够的历史数据，或与train.csv拼接后再预测。"
        )
    
    X_test = X_test.astype('float32')
    
    # 加载模型
    print(f"\n>>> [模型] 加载ImprovedStockGRU模型...")
    model_path = './model/gru_model.pth'
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到模型文件: {model_path}，请先运行训练脚本！")
    
    model = ImprovedStockGRU(
        input_dim=GRU_INPUT_DIM,
        hidden_dim=GRU_HIDDEN_DIM,
        num_layers=GRU_NUM_LAYERS,
        dropout=GRU_DROPOUT
    ).to(device)
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    print(f">>> [模型] 模型加载成功: {model_path}")
    
    # 批量预测
    print(f"\n>>> [预测] 开始预测5日收益率...")
    predictions_list = []
    
    with torch.no_grad():
        for i in range(0, len(X_test), GRU_BATCH_SIZE):
            batch_x = torch.FloatTensor(X_test[i : i + GRU_BATCH_SIZE]).to(device)
            batch_preds = model(batch_x).cpu().numpy().flatten()
            predictions_list.append(batch_preds)
    
    predictions = np.concatenate(predictions_list, axis=0)
    
    # 将预测结果添加到info_df
    info_df['pred_return'] = predictions
    
    print(f">>> [预测] 预测完成")
    print(f">>> [统计] 预测收益率 - 均值: {predictions.mean():.4f}")
    print(f">>> [统计] 预测收益率 - 标准差: {predictions.std():.4f}")
    print(f">>> [统计] 预测收益率 - 最小: {predictions.min():.4f}")
    print(f">>> [统计] 预测收益率 - 最大: {predictions.max():.4f}")
    
    # 生成投资组合
    print(f"\n>>> [组合] 生成投资组合...")
    result_df = generate_portfolio(
        info_df,
        max_stocks=MAX_STOCKS,
        cash_buffer=CASH_BUFFER,
        min_return=MIN_EXPECTED_RETURN
    )
    
    # 显示预测组合
    print("\n" + "=" * 80)
    print("预测投资组合:")
    print("=" * 80)
    
    if len(result_df) > 0:
        # 添加详细信息用于分析
        for idx, row in result_df.iterrows():
            stock_id = row['stock_id']
            stock_code = int(stock_id)
            stock_info = info_df[info_df['股票代码'] == stock_code].iloc[0]
            
            print(f"  {stock_id}: 权重={row['weight']:.4f}, "
                  f"预期收益={stock_info['pred_return']:.4f}, "
                  f"波动率={stock_info['volatility_210d']:.4f}")
        
        print(f"\n  总权重: {result_df['weight'].sum():.4f}")
        print(f"  现金持仓: {1 - result_df['weight'].sum():.4f}")
    else:
        print("  无符合条件的股票，全部持有现金")
    
    print("=" * 80)
    
    # 保存结果
    os.makedirs('./output', exist_ok=True)
    output_path = './output/result.csv'
    result_df.to_csv(output_path, index=False, encoding='utf-8')
    
    print(f"\n>>> [完成] 结果已保存至: {output_path}")
    
    # 验证输出格式
    print(f"\n>>> [验证] 检查输出格式...")
    check_df = pd.read_csv(output_path)
    
    assert 'stock_id' in check_df.columns, "缺少stock_id列"
    assert 'weight' in check_df.columns, "缺少weight列"
    assert len(check_df) <= MAX_STOCKS, f"股票数量超过{MAX_STOCKS}只"
    assert check_df['weight'].sum() <= 1.0, "权重之和超过1"
    
    print(f"    ✓ 股票数量: {len(check_df)} (≤ {MAX_STOCKS})")
    print(f"    ✓ 权重之和: {check_df['weight'].sum():.4f} (≤ 1.0)")
    print(f"    ✓ 格式检查通过")
    
    return result_df

if __name__ == "__main__":
    test_pipeline(
        test_csv_path="./data/test_expanded.csv",
        train_csv_path="./data/train_expanded.csv"
    )