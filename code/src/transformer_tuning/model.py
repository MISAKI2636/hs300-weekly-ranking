import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

# 位置编码模块
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)
class CrossStockAttention(nn.Module):
    """股票间交互注意力模块"""
    def __init__(self, d_model, nhead, dropout=0.1):
        super(CrossStockAttention, self).__init__()
        self.cross_attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, stock_features, key_padding_mask=None):
        # stock_features: [batch, num_stocks, d_model]
        # 股票间交互：每只股票都关注其他股票的特征
        attended, _ = self.cross_attention(
            stock_features,
            stock_features,
            stock_features,
            key_padding_mask=key_padding_mask,
        )
        output = self.norm(stock_features + self.dropout(attended))
        return output

class FeatureAttention(nn.Module):
    """特征注意力模块 — 带时间衰减门控

    在原有特征注意力基础上增加 temporal decay gate:
    - 越近的交易日权重越高（指数衰减偏置）
    - 模型可学习是否关注近期 vs 远期特征
    """
    def __init__(self, d_model, seq_len, dropout=0.1):
        super(FeatureAttention, self).__init__()
        self.seq_len = seq_len
        self.attention = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
            nn.Softmax(dim=1)
        )
        # 时间衰减门控：可学习的 bias 加到 attention logits 上
        self.temporal_bias = nn.Parameter(torch.zeros(1, seq_len, 1))
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # x: [batch*num_stocks, seq_len, d_model]
        attn_logits = self.attention[0:3](x)  # raw logits before softmax
        # 最后一步: Linear(d_model//2, 1) → [batch*num_stocks, seq_len, 1]
        raw = self.attention[3](attn_logits)
        # 加上可学习的时间偏置（越近权重越高）
        seq_len = x.size(1)
        temporal_bias = self.temporal_bias[:, :seq_len, :]
        attention_weights = F.softmax(raw + temporal_bias, dim=1)
        attended = torch.sum(x * attention_weights, dim=1)  # [batch*num_stocks, d_model]
        return self.dropout(attended)


class KLinePatternAttention(nn.Module):
    """K线形态注意力模块

    专门捕捉 OHLC（开高低收）K 线组合的形态模式：
    - 通过卷积核对最近 K 线提取局部形态特征（如吞没、锤子线、三连阳等）
    - 然后用自注意力对提取的形态 pattern 做加权聚合
    - 输出形态向量拼接到主特征中，增强对短期走势的识别
    """
    def __init__(self, d_model, seq_len, dropout=0.1):
        super(KLinePatternAttention, self).__init__()
        # 卷积提取局部 K 线形态 (kernel=3 覆盖三日K线组合, padding保持长度不变)
        self.conv3 = nn.Conv1d(d_model, d_model // 2, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(d_model, d_model // 2, kernel_size=5, padding=2)
        # 形态之间的自注意力
        self.pattern_attn = nn.MultiheadAttention(d_model // 2, num_heads=2, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model // 2)
        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(d_model // 2, d_model)
        
    def forward(self, x):
        # x: [batch*num_stocks, seq_len, d_model]
        # 转置为 [batch*num_stocks, d_model, seq_len] 用于 Conv1d
        x_t = x.transpose(1, 2)
        c3 = F.relu(self.conv3(x_t))  # [batch*num_stocks, d_model//2, seq_len]
        c5 = F.relu(self.conv5(x_t))  # [batch*num_stocks, d_model//2, seq_len]
        combined = (c3 + c5).transpose(1, 2)  # [batch*num_stocks, seq_len, d_model//2]
        # 自注意力聚合形态特征
        pattern_features, _ = self.pattern_attn(combined, combined, combined)
        pattern_features = self.norm(combined + self.dropout(pattern_features))
        # 对时间维做均值池化 → [batch*num_stocks, d_model//2]
        pooled = pattern_features.mean(dim=1)
        return self.output_proj(pooled)  # [batch*num_stocks, d_model]

class StockTransformer(nn.Module):
    def __init__(self, input_dim, config, num_stocks, emb_dim=16):
        super(StockTransformer, self).__init__()
        self.model_type = 'RankingTransformer'
        self.config = config
        self.num_stocks = num_stocks
        self.stock_emb_dim = config.get('stock_emb_dim', emb_dim)
        
        # 输入投影层
        self.input_proj = nn.Linear(input_dim, config['d_model'])
        self.pos_encoder = PositionalEncoding(config['d_model'], config['dropout'], config['sequence_length'])
        
        # 时序特征提取
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config['d_model'],
            nhead=config['nhead'],
            dim_feedforward=config['dim_feedforward'],
            dropout=config['dropout'],
            batch_first=True
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=config['num_layers'])
        
        # 特征注意力（带时间衰减门控）
        self.feature_attention = FeatureAttention(config['d_model'], config['sequence_length'], config['dropout'])
        # K线形态注意力：捕捉短期K线组合形态模式
        self.kline_attention = KLinePatternAttention(config['d_model'], config['sequence_length'], config['dropout'])
        # 融合投影：将特征注意力 + K线形态注意力拼接后投影回 d_model
        self.attention_fusion = nn.Linear(config['d_model'] * 2, config['d_model'])

        # 股票 ID 只走 embedding，不作为连续数值特征输入 scaler/Transformer
        self.stock_embedding = nn.Embedding(num_stocks, self.stock_emb_dim)
        self.stock_fusion = nn.Linear(config['d_model'] + self.stock_emb_dim, config['d_model'])
        
        # 股票间交互注意力
        self.cross_stock_attention = CrossStockAttention(config['d_model'], config['nhead'], config['dropout'])
        
        # 排序特异性层
        self.ranking_layers = nn.Sequential(
            nn.Linear(config['d_model'], config['d_model']),
            nn.LayerNorm(config['d_model']),
            nn.ReLU(),
            nn.Dropout(config['dropout']),
            nn.Linear(config['d_model'], config['d_model'] // 2),
            nn.LayerNorm(config['d_model'] // 2),
            nn.ReLU(),
            nn.Dropout(config['dropout'])
        )
        
        hidden_dim = config['d_model'] // 2
        self.rank_head = nn.Linear(hidden_dim, 1)
        self.return_head = nn.Linear(hidden_dim, 1)
        self.top_head = nn.Linear(hidden_dim, 1)
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        """初始化模型权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, src, stock_indices=None, return_dict=False):
        # src: [batch, num_stocks, seq_len, feature_dim]
        batch_size, num_stocks, seq_len, feature_dim = src.size()
        
        # 重塑为 [batch*num_stocks, seq_len, feature_dim]
        src_reshaped = src.view(batch_size * num_stocks, seq_len, feature_dim)
        
        # 输入投影和位置编码
        src_proj = self.input_proj(src_reshaped)  # [batch*num_stocks, seq_len, d_model]
        src_proj = self.pos_encoder(src_proj)
        
        # 时序特征提取
        temporal_features = self.temporal_encoder(src_proj)  # [batch*num_stocks, seq_len, d_model]
        
        # 特征注意力聚合（带时间衰减门控，近期K线权重更高）
        feat_attn = self.feature_attention(temporal_features)  # [batch*num_stocks, d_model]
        # K线形态注意力：捕捉局部K线组合形态（吞没、锤子线等）
        kline_feat = self.kline_attention(temporal_features)    # [batch*num_stocks, d_model]
        # 融合特征注意力 + K线形态注意力
        aggregated_features = self.attention_fusion(
            torch.cat([feat_attn, kline_feat], dim=-1)
        )  # [batch*num_stocks, d_model]
        
        # 重塑回股票维度用于股票间交互
        stock_features = aggregated_features.view(batch_size, num_stocks, -1)  # [batch, num_stocks, d_model]

        if stock_indices is None:
            stock_indices = torch.arange(num_stocks, device=src.device).unsqueeze(0).expand(batch_size, -1)
        else:
            stock_indices = stock_indices.to(src.device)

        valid_stock_mask = stock_indices >= 0
        stock_lookup = stock_indices.clamp(min=0, max=self.num_stocks - 1)
        stock_emb = self.stock_embedding(stock_lookup)
        stock_emb = stock_emb * valid_stock_mask.unsqueeze(-1).to(stock_emb.dtype)
        stock_features = self.stock_fusion(torch.cat([stock_features, stock_emb], dim=-1))
        stock_features = stock_features * valid_stock_mask.unsqueeze(-1).to(stock_features.dtype)
        
        # 股票间交互注意力
        key_padding_mask = ~valid_stock_mask if stock_indices is not None else None
        interactive_features = self.cross_stock_attention(stock_features, key_padding_mask=key_padding_mask)  # [batch, num_stocks, d_model]
        interactive_features = interactive_features * valid_stock_mask.unsqueeze(-1).to(interactive_features.dtype)
        
        # 重塑回原形状
        interactive_features = interactive_features.view(batch_size * num_stocks, -1)
        
        # 排序特异性变换
        ranking_features = self.ranking_layers(interactive_features)  # [batch*num_stocks, d_model//2]
        
        rank_scores = self.rank_head(ranking_features).view(batch_size, num_stocks)
        return_pred = self.return_head(ranking_features).view(batch_size, num_stocks)
        top_logits = self.top_head(ranking_features).view(batch_size, num_stocks)

        if return_dict:
            return {
                'rank': rank_scores,
                'return': return_pred,
                'top': top_logits,
            }

        return rank_scores
