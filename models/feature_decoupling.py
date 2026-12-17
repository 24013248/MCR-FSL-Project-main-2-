# -*- coding: utf-8 -*-
"""
模块C：特征重建与解耦模块（对应权利要求步骤C1-C5，式(5)-(10)）。

- 任务级记忆向量 M ∈ R^d（初始为零、不参与梯度更新），EMA 更新；
- 当前融合特征 Zcur 与历史记忆 M_{t-1} 拼接 → 联合特征 Zcomb ∈ R^(B×2d)；
- 解耦网络 = 共享分支 + 特定分支（两个 MLP），输出模态共享特征 Zsh 与模态特定特征 Zsp；
- 重建特征 Zrec = Zsh + Zsp；重建损失在模型层计算（锚定支持集全局视觉特征）；
- 记忆更新：M_t = α·M_{t-1} + (1-α)·mean(Zsh)，仅训练时执行。
"""
import torch
import torch.nn as nn


class FeatureDecouplingModule(nn.Module):
    def __init__(self, feature_dim=512, memory_momentum=0.9):
        super().__init__()
        self.feature_dim = feature_dim
        self.momentum = memory_momentum
        # 步骤C1：任务级记忆向量，初始化为零，注册为持久状态、不参与梯度更新
        self.register_buffer('memory_bank', torch.zeros(1, feature_dim))
        self._memory_ready = False
        # 式(7)：共享分支（类别核心语义）与特定分支（属性干扰信息）
        self.shared_branch = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim), nn.ReLU(),
            nn.Linear(feature_dim, feature_dim))
        self.specific_branch = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim), nn.ReLU(),
            nn.Linear(feature_dim, feature_dim))

    def update_memory(self, z_shared):
        """式(10)：M_t = α·M_{t-1} + (1-α)·mean(Zsh)"""
        cur_mean = z_shared.mean(dim=0, keepdim=True).detach()
        if not self._memory_ready:
            self.memory_bank.data = cur_mean
            self._memory_ready = True
        else:
            self.memory_bank.data = (self.momentum * self.memory_bank.data
                                     + (1.0 - self.momentum) * cur_mean)

    def _combined(self, feat):
        """式(6)：当前特征与历史记忆在特征维拼接 → [B, 2d]"""
        mem = self.memory_bank.expand(feat.size(0), -1)
        return torch.cat([feat, mem], dim=1)

    def forward(self, z_t_prime, z_i_prime):
        """输入模块B输出 Zt′、Zi′；返回 (Zsh, Zsp, Zrec)"""
        z_cur = (z_t_prime + z_i_prime) / 2                    # 式(5)
        combined = self._combined(z_cur)
        z_shared = self.shared_branch(combined)                # 式(7) 上
        z_specific = self.specific_branch(combined)            # 式(7) 下
        z_rec = z_shared + z_specific                          # 式(8)
        if self.training:
            self.update_memory(z_shared)
        return z_shared, z_specific, z_rec

    def query_shared(self, z_q):
        """查询集共享分支映射（模块D1）：与记忆拼接后走共享分支，
        使查询特征与支持集模态共享特征处于同一特征空间。"""
        return self.shared_branch(self._combined(z_q))
