# -*- coding: utf-8 -*-
"""
整体模型：模块A 特征提取 → 模块B 双路注意力 → 模块C 解耦重建(记忆回放)
→ 模块D 查询自解耦 + 原型分类。返回 (logits, Lrec)。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .multi_modal_extractor import MultiModalExtractor
from .bi_attention import BiAttention
from .feature_decoupling import FeatureDecouplingModule
from .classifier import PrototypeClassifier


class MCR_FSL_Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.device = config.get('device', 'cpu')
        feature_dim = config.get('feature_dim', 512)
        n_heads = config.get('n_heads', 8)
        # 模块A
        self.extractor = MultiModalExtractor(device=self.device)
        # 模块B
        self.bi_attention = BiAttention(embed_dim=feature_dim, num_heads=n_heads)
        # 模块C
        self.decoupling = FeatureDecouplingModule(
            feature_dim=feature_dim,
            memory_momentum=config.get('memory_alpha', 0.9))
        # 模块D1：查询集自解耦（视觉特征对自身做自注意力）
        self.self_attention = nn.MultiheadAttention(feature_dim, n_heads, batch_first=True)
        self.self_norm = nn.LayerNorm(feature_dim)
        # 模块D2/D3：原型分类器
        self.classifier = PrototypeClassifier()

    def forward(self, support_imgs, support_texts, support_labels, query_imgs):
        # 模块A：token级特征 + 全局特征
        s_tok, s_glob, s_txt_tok, _s_txt_glob, q_tok, _q_glob = self.extractor(
            support_imgs, support_texts, query_imgs)
        # 模块B：双路注意力（token级）→ 优化特征 Zt′、Zi′
        z_t_prime, z_i_prime = self.bi_attention(s_txt_tok, s_tok)
        # 模块C：解耦 + 重建 + 记忆回放
        z_shared, _z_specific, z_rec = self.decoupling(z_t_prime, z_i_prime)
        # 式(9)：重建损失（锚定支持集全局视觉特征 Zg）
        l_rec = F.mse_loss(z_rec, s_glob)
        # 模块D1：查询自解耦（自注意力 + 残差 + 层归一化 → 池化 → 共享分支）
        q_out, _ = self.self_attention(query=q_tok, key=q_tok, value=q_tok)
        z_q = self.self_norm(q_tok + q_out).mean(dim=1)
        z_qsh = self.decoupling.query_shared(z_q)
        # 模块D2/D3：原型分类 logits = -欧氏距离
        logits = self.classifier(z_shared, support_labels, z_qsh)
        return logits, l_rec
