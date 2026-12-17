# -*- coding: utf-8 -*-
"""评估工具：episode 采样 + top-1 准确率 + SSA/DSA/HM。"""
import torch
from torch.utils.data import DataLoader

from data.sampler import CategoriesSampler


@torch.no_grad()
def evaluate(model, dataset, n_way, n_shot, n_query, device,
             episodes=100, with_ssa_dsa=False):
    """在数据集上评估。返回 (acc, ssa, dsa, hm)；ssa/dsa/hm 在未启用时为 None。"""
    model.eval()
    sampler = CategoriesSampler(dataset.label, n_batch=episodes,
                                n_cls=n_way, n_per=n_shot + n_query)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0)

    correct = total = 0
    ssa_correct = ssa_total = dsa_correct = dsa_total = 0

    for data, _labels, indices in loader:
        data = data.to(device)
        data = data.view(n_way, n_shot + n_query, *data.shape[1:])
        support_imgs = data[:, :n_shot].contiguous().view(-1, *data.shape[2:])
        query_imgs = data[:, n_shot:].contiguous().view(-1, *data.shape[2:])

        # 样本位置索引（用于取文本/属性）
        indices = indices.view(n_way, n_shot + n_query)
        support_pos = indices[:, :n_shot].contiguous().view(-1)
        support_texts = dataset.get_texts(support_pos)
        support_labels = torch.arange(n_way).repeat_interleave(n_shot).to(device)
        query_labels = torch.arange(n_way).repeat_interleave(n_query).to(device)

        logits, _l_rec = model(support_imgs, support_texts, support_labels, query_imgs)
        pred = logits.argmax(dim=1)
        correct += (pred == query_labels).sum().item()
        total += query_labels.size(0)

        if with_ssa_dsa:
            # SSA/DSA：查询样本属性是否出现在同类支持集属性中
            s_attr_sets = {}
            for k in range(n_way):
                s_attr_sets[k] = set(
                    dataset.get_attr(int(support_pos[j]))
                    for j in range(k * n_shot, (k + 1) * n_shot))
            query_pos = indices[:, n_shot:].contiguous().view(-1)
            for j in range(query_pos.size(0)):
                a = dataset.get_attr(int(query_pos[j]))
                rel = int(query_labels[j])
                if a in s_attr_sets[rel]:
                    ssa_total += 1
                    ssa_correct += int(pred[j] == query_labels[j])
                else:
                    dsa_total += 1
                    dsa_correct += int(pred[j] == query_labels[j])

    model.train()
    acc = 100.0 * correct / max(total, 1)
    if with_ssa_dsa:
        ssa = 100.0 * ssa_correct / max(ssa_total, 1)
        dsa = 100.0 * dsa_correct / max(dsa_total, 1)
        hm = 2 * ssa * dsa / (ssa + dsa) if (ssa + dsa) > 0 else 0.0
        return acc, ssa, dsa, hm
    return acc, None, None, None
