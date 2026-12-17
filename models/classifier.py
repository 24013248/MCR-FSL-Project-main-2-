import torch
import torch.nn as nn
import torch.nn.functional as F

# D
class PrototypeClassifier(nn.Module):
    def __init__(self):
        super(PrototypeClassifier, self).__init__()

    def forward(self, support_feats, support_labels, query_feats):
        """
        基于原型的分类器
        support_feats: (N_way * K_shot, Dim)
        support_labels: (N_way * K_shot)
        query_feats: (N_query, Dim)
        """
        # 获取类别数量
        n_way = len(torch.unique(support_labels))

        # 计算每个类别的原型 (Prototype)
        prototypes = []
        for i in range(n_way):
            # 找到属于第i类的所有样本特征
            mask = support_labels == i
            class_feats = support_feats[mask]
            # 计算均值作为原型
            prototype = class_feats.mean(dim=0)
            prototypes.append(prototype)

        prototypes = torch.stack(prototypes)  # (N_way, Dim)

        # 计算查询集样本到原型的距离 (欧氏距离)
        # Expand dims for broadcasting
        # query: (N_q, 1, D), proto: (1, N_way, D)
        dists = torch.cdist(query_feats.unsqueeze(0), prototypes.unsqueeze(0)).squeeze(0)

        # 输出Logits (距离越小，Logits越大，取负数)
        logits = -dists

        return logits