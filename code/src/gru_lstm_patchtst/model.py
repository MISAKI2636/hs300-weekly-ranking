import torch
import torch.nn as nn
import math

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

class StockPatchTST(nn.Module):
    """
    第二阶段：轻量级 Patch Time Series Transformer
    将时间序列切分为 Patch 进行全局自注意力计算，并融合 GRU 特征
    """
    def __init__(self, seq_len=20, input_dim=19, patch_len=5, stride=5, 
                 gru_feature_dim=3, d_model=64, n_heads=4, e_layers=2, dropout=0.2):
        """
        参数说明：
        - seq_len: 输入序列的总长度 (例如 20 天)
        - patch_len: 每个 Patch 包含的时间步数 (例如 5 天为一周)
        - stride: 切割 Patch 的步长 (通常与 patch_len 相同，即不重叠切割)
        - d_model: Transformer 内部的隐藏层维度
        """
        super(StockPatchTST, self).__init__()
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.stride = stride
        
        # 计算 Patch 的数量
        self.num_patches = (seq_len - patch_len) // stride + 1
        
        # 1. Patch 投影层：将每个 Patch 扁平化后映射到 d_model 维度
        # 输入维度: patch_len * input_dim (例如 5 * 8 = 40)
        self.patch_proj = nn.Linear(patch_len * input_dim, d_model)
        
        # 2. 可学习的位置编码 (Positional Encoding)
        # 维度: (1, num_patches, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, self.num_patches, d_model))
        
        # 3. Transformer 编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=n_heads,
            dim_feedforward=d_model * 2, # 控制前馈网络大小，节省显存
            dropout=dropout, 
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=e_layers)
        
        # 4. 展平与融合输出层
        self.flatten = nn.Flatten()
        self.fc = nn.Sequential(
            nn.Linear(self.num_patches * d_model + gru_feature_dim, 64),
            nn.LayerNorm(64), # 引入 LayerNorm 增加训练稳定性
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x_seq, x_gru):
        # x_seq: (batch_size, seq_len, input_dim)
        batch_size = x_seq.size(0)
        
        # --- 步骤 1: Patching (序列切块) ---
        patches = []
        for i in range(self.num_patches):
            start = i * self.stride
            end = start + self.patch_len
            # 截取对应时间段，并展平局部特征
            # 形状变化: (batch, patch_len, input_dim) -> (batch, patch_len * input_dim)
            patch = x_seq[:, start:end, :].reshape(batch_size, -1)
            patches.append(patch.unsqueeze(1)) # 增加序列维度
            
        # 拼接成 Patch 序列: (batch_size, num_patches, patch_len * input_dim)
        patches = torch.cat(patches, dim=1)
        
        # --- 步骤 2: 线性投影与位置编码 ---
        # x 维度: (batch_size, num_patches, d_model)
        x = self.patch_proj(patches) + self.pos_enc
        
        # --- 步骤 3: 全局自注意力计算 ---
        # 此时 Transformer 只在 num_patches (如 4 个块) 之间计算 Attention，而非 20 步
        out = self.transformer_encoder(x)
        
        # --- 步骤 4: 展平并融合第一阶段的 GRU 特征 ---
        out_flat = self.flatten(out) # 维度: (batch_size, num_patches * d_model)
        combined_features = torch.cat((out_flat, x_gru), dim=1)
        
        # --- 步骤 5: 最终回归预测 ---
        return self.fc(combined_features)