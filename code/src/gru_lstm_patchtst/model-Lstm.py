import torch
import torch.nn as nn

class StockGRU(nn.Module):
    """
    第一阶段：GRU 特征提取模型
    """
    def __init__(self, input_dim=8, hidden_dim=300, num_layers=3, output_dim=3, dropout=0.2):
        super(StockGRU, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        out, _ = self.gru(x)
        # 取最后一个时间步的隐藏状态作为输出进行预测
        out = self.fc(out[:, -1, :])
        return out

class StockLSTM(nn.Module):
    """
    第二阶段：LSTM 预测模型 (引入 Attention 机制)
    融合原始时序特征与第一阶段 GRU 的预测特征
    """
    def __init__(self, seq_input_dim=8, gru_feature_dim=3, hidden_dim=128, num_layers=2, dropout=0.2):
        super(StockLSTM, self).__init__()
        # LSTM 处理原始时间序列，提取更深层的时序依赖
        self.lstm = nn.LSTM(seq_input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        
        # --- 新增：注意力机制层 ---
        # 通过线性变换和 Tanh 激活函数，计算每个时间步的重要性得分
        self.attention_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # 全连接层：融合 Attention 提取的时序特征和 GRU 预测的辅助特征
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim + gru_feature_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1) # 输出最终的涨跌幅预测
        )
        
    def forward(self, x_seq, x_gru):
        # x_seq: 原始时间序列 (batch_size, seq_len, seq_input_dim)
        # lstm_out: 包含所有时间步的隐藏状态 (batch_size, seq_len, hidden_dim)
        lstm_out, _ = self.lstm(x_seq)
        
        # --- 新增：计算注意力权重并获取上下文向量 ---
        # 1. 计算每个时间步的得分 (batch_size, seq_len, 1)
        attention_scores = self.attention_layer(lstm_out)
        
        # 2. 使用 Softmax 将得分归一化为注意力权重，总和为 1 (batch_size, seq_len, 1)
        attention_weights = torch.softmax(attention_scores, dim=1)
        
        # 3. 将注意力权重与 LSTM 输出相乘，并在时间步维度求和
        # context_vector 融合了所有时间步的信息，重点突出了高权重的天数 (batch_size, hidden_dim)
        context_vector = torch.sum(attention_weights * lstm_out, dim=1)
        
        # 拼接特征 (融合阶段) - 将原来的最后一个时间步替换为基于 Attention 的上下文向量
        combined_features = torch.cat((context_vector, x_gru), dim=1)
        
        # 回归预测
        return self.fc(combined_features)