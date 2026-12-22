import os
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
import pickle
from model import StockLSTM

# 引入必要的配置
from config_rank import MACRO_FEATURES

def inference(X_test, info_df):
    """
    执行推理流。
    参数:
    X_test: shape [当前交易日市场股票总数, SEQ_LEN, Input_Dim]
    info_df: 包含股票代码、volatility_210d及macro特征的DataFrame
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(">>> 开始执行 LSTM 时序特征提取...")
    # 1. 加载单股时序特征提取器 LSTM
    input_dimension = X_test.shape[2]
    lstm_model = StockLSTM(input_dim=input_dimension).to(device)
    
    # 【修复】对齐训练时保存的模型名称
    lstm_model.load_state_dict(torch.load('./model_rank/lstm_model.pth', map_location=device))
    lstm_model.eval()
    
    # 2. 提取各个股票自己的时序特征
    lstm_features = []
    with torch.no_grad():
        for i in range(0, len(X_test), 256):
            batch_x = torch.FloatTensor(X_test[i:i+256]).to(device)
            lstm_features.append(lstm_model(batch_x).cpu().numpy())
    info_df['lstm_temporal_score'] = np.concatenate(lstm_features, axis=0).flatten()
    
    print(">>> 开始执行 XGBoost 截面竞价预测...")
    # 3. 载入融合预测方法（XGBoost）
    # 【修复】对齐训练时保存的模型名称
    with open('./model_rank/xgb_ranker.pkl', 'rb') as f:
        xgb_ranker = pickle.load(f)
        
    # 【修复】严格对齐训练时的特征列顺序和命名
    macro_cols = [f"macro_{f}" for f in MACRO_FEATURES]
    xgb_features = ['lstm_temporal_score', 'volatility_210d'] + macro_cols
    
    # 4. 执行全局截面竞价预测
    dtest = xgb.DMatrix(info_df[xgb_features].values)
    info_df['final_rank_score'] = xgb_ranker.predict(dtest)
    
    # 5. 严格执行过滤与仓位控制
    # 按照预测的排序分进行倒序（打分越高排越前）
    final_portfolio = info_df.sort_values(by='final_rank_score', ascending=False).head(5).copy()
    
    # 风险平价权重分配（对冲高波动风险）
    scores = final_portfolio['final_rank_score'].values
    scores_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
    base_w = np.sqrt(scores_norm + 1e-8)
    
    vols = final_portfolio['volatility_210d'].values
    vol_adjusted_w = (base_w / base_w.sum()) / (vols + 1e-8)
    
    # 归一化，满仓应对截面选股测试
    final_portfolio['weight'] = vol_adjusted_w / vol_adjusted_w.sum()
    
    # 6. 落表输出
    os.makedirs('./output', exist_ok=True)
    result_df = pd.DataFrame({
        'stock_id': final_portfolio['股票代码'],
        'weight': final_portfolio['weight'].round(4)
    })
    result_df.to_csv('./output/result.csv', index=False, encoding='utf-8')
    print(">>> LSTM时序+截面融合预测完成。结果已保存至 ./output/result.csv。")
    
    return result_df

# 测试桩 (Mock)
if __name__ == "__main__":
    # 引入你的数据预处理工具 (确保路径正确)
    from utils_lstm import preprocess_data_lstm
    print(">>> [Predict] 正在加载与预处理测试数据...")
    # 假设你的预测集文件叫 test_expanded_with_hk.csv,请替换为真实的文件路径
    test_csv_path = "./data/train_expanded_with_hk.csv"
    # 🔒 全局数据清洗:修复弃用语法
    df_test = pd.read_csv(test_csv_path).replace([np.inf, -np.inf], np.nan)
    df_test = df_test.ffill().fillna(0)  # 使用新语法替代 fillna(method='ffill')
    X_test, _, info_df, _ = preprocess_data_lstm(df_test)
    print(f">>> 数据准备完毕，共 {len(X_test)} 条样本。开始进入推理流...")
    inference(X_test, info_df)