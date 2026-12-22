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