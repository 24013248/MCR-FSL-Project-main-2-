# -*- coding: utf-8 -*-
"""
模块A：多模态特征提取模块（对应权利要求步骤A1/A2）。

- 骨干：CLIP ViT-B/32（视觉、文本输出均为 d=512，冻结、float32）；
- 输出 token 级特征序列（供模块B双路注意力使用）与全局特征（供重建约束使用）：
    图像局部视觉特征序列 f(x_i) ∈ R^(B×Lv×d)，Lv=50；全局视觉特征 f(x_i) ∈ R^(B×d)
    文本语义特征序列   g(x_i) ∈ R^(B×Lt×d)，Lt=77；全局文本特征 g(x_i) ∈ R^(B×d)
- 查询集仅提取图像特征，不使用文本模态。
"""
import torch
import torch.nn as nn
import clip


class MultiModalExtractor(nn.Module):
    def __init__(self, backbone_name='ViT-B/32', device='cpu'):
        super().__init__()
        self.device = device
        self.model, self.preprocess = clip.load(backbone_name, device=device, jit=False)
        # 冻结 CLIP 全部参数，防止小样本过拟合
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.float()
        self.feature_dim = 512  # ViT-B/32 输出维度

    @torch.no_grad()
    def extract_image_tokens(self, images):
        """图像 → 局部视觉特征序列 [B, Lv, 512] + 全局视觉特征 [B, 512]"""
        visual = self.model.visual
        x = visual.conv1(images)                                  # [B, 768, 7, 7]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)  # [B, 49, 768]
        cls = visual.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1)                            # [B, 50, 768]
        x = x + visual.positional_embedding.to(x.dtype)
        x = visual.ln_pre(x)
        x = x.permute(1, 0, 2)
        x = visual.transformer(x)
        x = x.permute(1, 0, 2)
        tokens = visual.ln_post(x) @ visual.proj                  # [B, 50, 512]
        glob = tokens[:, 0, :]                                    # [B, 512]（CLS，与官方 encode_image 一致）
        return tokens, glob

    @torch.no_grad()
    def extract_text_tokens(self, text_list):
        """文本 → 语义特征序列 [B, 77, 512] + 全局语义特征 [B, 512]"""
        text_tokens = clip.tokenize(text_list).to(self.device)    # [B, 77]
        x = self.model.token_embedding(text_tokens)               # [B, 77, 512]
        x = x + self.model.positional_embedding
        x = x.permute(1, 0, 2)
        x = self.model.transformer(x)
        x = x.permute(1, 0, 2)
        tokens = self.model.ln_final(x)                           # [B, 77, 512]
        eot = text_tokens.argmax(dim=-1)
        glob = tokens[torch.arange(tokens.shape[0]), eot] @ self.model.text_projection  # [B, 512]
        return tokens, glob

    def forward(self, support_imgs, support_texts, query_imgs):
        """返回 (支持图像token, 支持图像全局, 支持文本token, 支持文本全局, 查询图像token, 查询图像全局)"""
        s_tok, s_glob = self.extract_image_tokens(support_imgs)
        s_txt_tok, s_txt_glob = self.extract_text_tokens(support_texts)
        q_tok, q_glob = self.extract_image_tokens(query_imgs)
        return s_tok, s_glob, s_txt_tok, s_txt_glob, q_tok, q_glob
