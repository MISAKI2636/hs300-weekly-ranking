import torch
import torch.nn as nn
import math

class ImprovedStockGRU(nn.Module):
    """
    改进的GRU模型：添加残差连接和更强的正则化
    
    核心改进：
    1. 简化架构：单阶段模型，直接预测5日收益率
    2. 残差连接：缓解梯度消失问题
    3. LayerNorm：增加训练稳定性
    4. 更强的Dropout：防止过拟合
    """
    def __init__(self, input_dim=10, hidden_dim=128, num_layers=2, dropout=0.4):
        super(ImprovedStockGRU, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # GRU层
        self.gru = nn.GRU(
            input_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True, 
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 残差投影层（将输入维度投影到隐藏层维度）
        self.residual_proj = nn.Linear(input_dim, hidden_dim)
        
        # 输出层：添加LayerNorm增加稳定性
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)  # 直接预测单一目标：5日收益率
        )
        
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: (batch_size, seq_len, input_dim)
        
        Returns:
            output: (batch_size, 1) - 预测的5日收益率
        """
        # GRU处理时序特征
        gru_out, _ = self.gru(x)  # (batch, seq_len, hidden_dim)
        
        # 残差连接：将输入序列的最后一步投影后与GRU输出相加
        last_step = x[:, -1, :]  # (batch, input_dim)
        residual = self.residual_proj(last_step)  # (batch, hidden_dim)
        
        # 融合GRU特征和残差
        combined = gru_out[:, -1, :] + residual  # (batch, hidden_dim)
        
        # 最终预测
        output = self.fc(combined)  # (batch, 1)
        
        return output


class StockGRU(nn.Module):
    """
    保留原始GRU模型定义以保持向后兼容
    但建议使用 ImprovedStockGRU
    """
    def __init__(self, input_dim=8, hidden_dim=300, num_layers=3, output_dim=3, dropout=0.2):
        super(StockGRU, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])
        return out


# 以下是原有的PatchTST模型，保留以供参考，但不推荐在当前场景使用
class StockPatchTST(nn.Module):
    """
    Patch Time Series Transformer
    
    注意：此模型在低信噪比的金融数据上容易过拟合，
    建议使用更简单的ImprovedStockGRU模型
    """
    def __init__(self, seq_len=20, input_dim=19, patch_len=5, stride=5, 
                 gru_feature_dim=3, d_model=64, n_heads=4, e_layers=2, dropout=0.2):
        super(StockPatchTST, self).__init__()
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.stride = stride
        
        self.num_patches = (seq_len - patch_len) // stride + 1
        
        self.patch_proj = nn.Linear(patch_len * input_dim, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, self.num_patches, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout, 
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=e_layers)
        
        self.flatten = nn.Flatten()
        self.fc = nn.Sequential(
            nn.Linear(self.num_patches * d_model + gru_feature_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x_seq, x_gru):
        batch_size = x_seq.size(0)
        
        patches = []
        for i in range(self.num_patches):
            start = i * self.stride
            end = start + self.patch_len
            patch = x_seq[:, start:end, :].reshape(batch_size, -1)
            patches.append(patch.unsqueeze(1))
            
        patches = torch.cat(patches, dim=1)
        x = self.patch_proj(patches) + self.pos_enc
        out = self.transformer_encoder(x)
        out_flat = self.flatten(out)
        combined_features = torch.cat((out_flat, x_gru), dim=1)
        
        return self.fc(combined_features)