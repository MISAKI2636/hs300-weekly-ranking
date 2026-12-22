import numpy as np
import pandas as pd
import torch
import warnings
import os
warnings.filterwarnings('ignore')

from config import *
# [修改1] 引入与 train.py 一致的 StockPatchTST，而不是 StockLSTM
from model import StockGRU, StockPatchTST  
from utils import preprocess_test_data

def test_pipeline(test_csv_path, train_csv_path="./data/train.csv"):
    if not os.path.exists(test_csv_path):
        raise FileNotFoundError(f"找不到测试数据文件: {test_csv_path}")
    
    print(">>> [Test] 读取测试数据...")

    # 1. 读取测试集
    test_df = pd.read_csv(test_csv_path)
    # 2. 读取训练集（用于提供历史上下文）
    if os.path.exists(train_csv_path):
        train_df = pd.read_csv(train_csv_path)
        
        # 为了保证波动率计算准确，我们需要至少前 210 天的数据
        # 取每个股票在训练集中的最后 210 条记录
        history_df = train_df.groupby('股票代码').tail(VOL_WINDOW)
        
        # 拼接历史数据和测试数据
        df = pd.concat([history_df, test_df], axis=0)
        # 去重，防止训练集末尾和测试集开头有重合
        df = df.drop_duplicates(subset=['股票代码', '日期']).sort_values(['股票代码', '日期'])
        print(f">>> [Test] 历史数据拼接完成，总记录数: {len(df)}")
    else:
        print(">>> [Warning] 未找到 train.csv，将尝试仅使用 test.csv (可能会导致数据不足报错)")
        df = test_df
    
    cols_to_convert = list(set(FEATURES + ['涨跌幅'])) 
    for col in cols_to_convert:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    df = df.fillna(method='ffill').fillna(0)
    
    print(">>> [Test] 提取最新测试特征 (无未来标签)...")
    X_test, info_df = preprocess_test_data(df)
    print(f">>> [Test] X_test 的形状为: {X_test.shape}")
    if len(X_test) == 0:
        raise ValueError("X_test 为空！测试集 test.csv 中的股票历史数据均不足 32 天 (SEQ_LEN)。\n"
                         "请将历史数据（如 train.csv 的最后一段）与 test.csv 拼接后再送入模型测试！")
                         
    X_test = X_test.astype('float32')
    
    # 为了方便第二阶段索引，记录原始顺序
    info_df['group_idx'] = np.arange(len(info_df))
    
    # ==========================================
    # 阶段一：加载 GRU 提取特征
    # ==========================================
    print("\n>>> [Test] 加载 GRU 模型提取特征...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    gru_model = StockGRU(input_dim=GRU_INPUT_DIM, hidden_dim=GRU_HIDDEN_DIM, 
                         num_layers=GRU_NUM_LAYERS, output_dim=GRU_OUTPUT_DIM, 
                         dropout=GRU_DROPOUT).to(device)
    gru_model.load_state_dict(torch.load('./model/gru_model.pth', map_location=device))
    gru_model.eval()
    
    gru_features_list = []

    # 分批次推理防 OOM
    with torch.no_grad():
        for i in range(0, len(X_test), GRU_BATCH_SIZE):
            batch_x = torch.FloatTensor(X_test[i : i + GRU_BATCH_SIZE]).to(device)
            batch_preds = gru_model(batch_x).cpu().numpy()
            gru_features_list.append(batch_preds)
            
    gru_features = np.concatenate(gru_features_list, axis=0)
    
    # ==========================================
    # 阶段二：加载 PatchTST 分组进行收益预测
    # ==========================================
    print("\n>>> [Test] 加载 PatchTST 模型进行收益预测...")
        
    # 测试集也需要进行波动率分组才能匹配对应的模型
    info_df['vol_group'] = pd.qcut(info_df['volatility_210d'], q=3, labels=['低', '中', '高'], duplicates='drop')
    info_df['stage2_pred_pct_chg'] = 0.0 # 修改了列名，使其更通用
    
    group_name_map = {'低': 'low', '中': 'mid', '高': 'high'}
    
    for group in ['低', '中', '高']:
        group_df = info_df[info_df['vol_group'] == group]
        indices = group_df['group_idx'].values
        if len(indices) == 0: continue
            
        # 1. 提取该分组的原始时序特征和 GRU 预测特征
        X_seq_group = X_test[indices]
        X_gru_group = gru_features[indices]
        
        # 2. 初始化并加载对应分组的 PatchTST 模型
        g_name = group_name_map[group]
        model_path = f'./model/lstm_model_{g_name}.pth' # 注意：你 train 里保存的文件名还是叫 lstm_model_xxx.pth
        
        if not os.path.exists(model_path):
            print(f">>> [Warning] 找不到分组模型 {model_path}，跳过该组！")
            continue
            
        # [修改2] 替换为 StockPatchTST 并填入与 train.py 完全一致的参数
        stage2_model = StockPatchTST(
            seq_len=20,           
            input_dim=GRU_INPUT_DIM,          
            patch_len=5,          
            stride=5,             
            gru_feature_dim=GRU_OUTPUT_DIM, 
            d_model=64,           
            n_heads=4,            
            e_layers=2,           
            dropout=0.3           
        ).to(device)
        
        stage2_model.load_state_dict(torch.load(model_path, map_location=device))
        stage2_model.eval()
        
        # 3. 分批预测防 OOM
        group_preds_list = []
        with torch.no_grad():
            for i in range(0, len(X_seq_group), GRU_BATCH_SIZE):
                b_seq = torch.FloatTensor(X_seq_group[i : i + GRU_BATCH_SIZE]).to(device)
                b_gru = torch.FloatTensor(X_gru_group[i : i + GRU_BATCH_SIZE]).to(device)
                b_preds = stage2_model(b_seq, b_gru).cpu().numpy().flatten()
                group_preds_list.append(b_preds)
                
        group_preds = np.concatenate(group_preds_list, axis=0)
        
        # 4. 回填预测结果
        info_df.loc[group_df.index, 'stage2_pred_pct_chg'] = group_preds
        
    # ==========================================
    # 阶段三：输出规范的 result.csv
    # ==========================================
    # 按预测收益率降序排序，选前 5 只
    latest_df = info_df.sort_values(by='stage2_pred_pct_chg', ascending=False)
    top_5 = latest_df.head(5)
    
    # 按赛题要求格式化输出：截断负收益预期，计算投资组合权重
    top_5.loc[top_5['stage2_pred_pct_chg'] < 0, 'stage2_pred_pct_chg'] = 0.0001 
    weight_sum = top_5['stage2_pred_pct_chg'].sum()
    
    if weight_sum > 0:
        top_5['weight'] = top_5['stage2_pred_pct_chg'] / weight_sum
    else:
        top_5['weight'] = 0.2 # 兜底策略：平分仓位

    result_df = pd.DataFrame({
        'stock_id': top_5['股票代码'].apply(lambda x: f"{int(x):06d}"), 
        'weight': top_5['weight'].round(4)  # 保留4位小数
    })
    
    print("\n>>> 预测投资组合：")
    print(result_df)
    
    # 检查并创建 output 目录
    os.makedirs('./output', exist_ok=True)
    # 结果写入挂载的 output 文件夹，满足评测系统抓取要求
    output_path = './output/result.csv'
    result_df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"\n>>> [Test] 已生成符合赛题要求的 {output_path} 文件！")

if __name__ == "__main__":
    test_pipeline(test_csv_path="./data/test_expanded.csv", train_csv_path="./data/train_expanded.csv")