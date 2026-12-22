import torch
import torch.nn as nn

class StockLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=96, num_layers=2, output_dim=1, dropout=0.5):
        super(StockLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM 主干网络
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # 激活与正则化层
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        
        # 线性映射层：将时序特征压缩为一个一维的“时序动量得分”
        self.fc = nn.Linear(hidden_dim, output_dim)
        
        # 如果需要提取中间层隐状态作为高维特征，可以保留这个投影层
        self.feature_projection = nn.Linear(hidden_dim, 16) 

    def forward(self, x):
        # x 形状: [Batch_Size, SEQ_LEN, Input_Dim]
        # h0 和 c0 默认初始化为 0
        lstm_out, (hn, cn) = self.lstm(x)
        
        # 取最后一个时间步的隐状态 (Last Time Step)
        # lstm_out[:, -1, :] 形状: [Batch_Size, Hidden_Dim]
        last_time_features = lstm_out[:, -1, :]
        
        # 经过全连接层得到该股票的绝对时序预测值
        out = self.dropout(last_time_features)
        pred_score = self.fc(out)
        
        return pred_score # 形状: [Batch_Size, 1]