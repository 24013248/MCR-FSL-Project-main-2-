# -*- coding: utf-8 -*-
"""
模块B：双路注意力模块（对应权利要求步骤B1/B2，式(1)-(4)）。

- 路1：文本作Q、图像作K/V → 图像引导的文本特征（Atten_image，式(1)）
- 路2：图像作Q、文本作K/V → 文本引导的图像特征（Atten_text，式(2)）
- 各自残差连接 + 层归一化（式(3)(4)），再池化得到优化后的全局特征 Zt′、Zi′ ∈ R^(B×d)。

输入为 token 级特征序列（模块A输出），多头注意力在多个 token 之间做真正的
选择性加权，避免"单向量注意力退化为线性映射"的问题。
"""
import torch.nn as nn


class BiAttention(nn.Module):
    def __init__(self, embed_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        # 路1：文本Q、图像K/V —— 图像引导文本注意力
        self.text_query_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        # 路2：图像Q、文本K/V —— 文本引导图像注意力
        self.image_query_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)  # 式(3)
        self.norm2 = nn.LayerNorm(embed_dim)  # 式(4)

    def forward(self, text_tokens, img_tokens):
        """
        text_tokens: [B, Lt, d]  文本语义特征序列
        img_tokens:  [B, Lv, d]  图像局部视觉特征序列
        返回: z_t_prime(Zt′), z_i_prime(Zi′) ∈ [B, d]
        """
        # 式(1)：图像引导的文本特征（文本在图像 token 上做注意力）
        t_out, _ = self.text_query_attn(query=text_tokens, key=img_tokens, value=img_tokens)
        # 式(2)：文本引导的图像特征（图像在文本 token 上做注意力）
        i_out, _ = self.image_query_attn(query=img_tokens, key=text_tokens, value=text_tokens)
        # 式(3)(4)：残差连接 + 层归一化（token 级）
        z_t = self.norm1(text_tokens + t_out)
        z_i = self.norm2(img_tokens + i_out)
        # 实施方式步骤B3：池化得到全局优化特征 [B, d]
        z_t_prime = z_t.mean(dim=1)
        z_i_prime = z_i.mean(dim=1)
        return z_t_prime, z_i_prime
