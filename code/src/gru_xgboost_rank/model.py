import torch
import torch.nn as nn

class StockGRU(nn.Module):
    """
    改进的 GRU 特征提取模型
    
    改进点：
    1. 添加 Layer Normalization 稳定训练
    2. 添加残差连接防止梯度消失
    3. 使用双向 GRU 捕获前后文信息
    4. 添加 L2 正则化
    """
    def __init__(self, input_dim=8, hidden_dim=128, num_layers=2, output_dim=1, dropout=0.4, use_sigmoid=False):
        super(StockGRU, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_sigmoid = use_sigmoid  # 是否使用 Sigmoid 激活（适配横截面排名目标）
        
        # 输入投影层（可选，用于残差连接）
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # 双向 GRU（bidirectional=True 会让输出维度翻倍）
        self.gru = nn.GRU(
            input_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True, 
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True  # 双向 GRU
        )
        
        # Layer Normalization（在时间维度上归一化）
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)  # *2 因为双向
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # 输出层（隐藏层维度 * 2 因为是双向）
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        batch_size = x.size(0)
        
        # GRU 前向传播
        gru_out, _ = self.gru(x)  # (batch_size, seq_len, hidden_dim*2)
        
        # Layer Normalization
        gru_out = self.layer_norm(gru_out)
        
        # 取最后一个时间步
        last_hidden = gru_out[:, -1, :]  # (batch_size, hidden_dim*2)
        
        # 残差连接（将输入的最后一个时间步投影后加到输出上）
        # 注意：这里的残差是将原始输入特征的信息保留到最终输出
        input_last = x[:, -1, :]  # (batch_size, input_dim)
        input_proj = self.input_proj(input_last)  # (batch_size, hidden_dim)
        
        # 将投影后的输入与 GRU 输出的前半部分相加（因为双向，我们只取前向部分做残差）
        residual_out = last_hidden[:, :self.hidden_dim] + input_proj
        # 拼接前向残差和后向输出
        combined = torch.cat([residual_out, last_hidden[:, self.hidden_dim:]], dim=1)
        
        # Dropout
        combined = self.dropout(combined)
        
        # 全连接层
        out = self.fc1(combined)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        
        # 【修改4】可选：如果预测目标是横截面排名（0-1），使用 Sigmoid 激活
        if self.use_sigmoid:
            out = torch.sigmoid(out)
        
        return out
