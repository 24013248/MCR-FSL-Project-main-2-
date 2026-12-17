# -*- coding: utf-8 -*-
"""训练脚本：episode 式元训练，损失 L = L_cls + λ_rec·L_rec。"""
import argparse
import json
import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.complete_model import MCR_FSL_Model
from data.dataset import CGQADataset
from data.sampler import CategoriesSampler
from utils.eval import evaluate


def _resolve(root_dir, path):
    if path and not os.path.isabs(path):
        return os.path.join(root_dir, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None)
    ap.add_argument('--episodes', type=int, default=None)
    ap.add_argument('--log-dir', default=None)
    args = ap.parse_args()

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = args.config or os.path.join(root_dir, 'configs', 'C-GQA.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    data_cfg = config.get('data', {})
    model_cfg = config.get('model', {})
    train_cfg = config.get('training', {})
    mem_cfg = config.get('memory', {})

    n_way = data_cfg.get('n_way', 5)
    n_shot = data_cfg.get('k_shot', 5)
    n_query = data_cfg.get('n_query', 15)
    train_episodes = args.episodes or train_cfg.get('episodes', 200)
    lr = float(train_cfg.get('lr', 1e-4))
    weight_decay = float(train_cfg.get('weight_decay', 1e-4))
    lambda_rec = float(train_cfg.get('lambda_rec', 0.1))
    val_freq = train_cfg.get('val_freq', 20)
    val_episodes = train_cfg.get('val_episodes', 20)
    log_dir = args.log_dir or _resolve(root_dir, train_cfg.get('log_dir', 'logs'))

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device={device}  episodes={train_episodes}  n_way={n_way} k_shot={n_shot} q={n_query}')
    os.makedirs(log_dir, exist_ok=True)

    data_root = _resolve(root_dir, data_cfg.get('root', 'datasets/C-GQA'))
    split_file = _resolve(root_dir, data_cfg.get('split_file'))

    # 模型（其内部 CLIP 预处理器作为数据变换）
    model = MCR_FSL_Model({
        'device': device,
        'feature_dim': model_cfg.get('feature_dim', 512),
        'n_heads': model_cfg.get('n_heads', 8),
        'memory_alpha': mem_cfg.get('alpha', 0.9),
    }).to(device)
    preprocess = model.extractor.preprocess

    train_dataset = CGQADataset(data_root, mode='train', transform=preprocess, split_file=split_file)
    val_dataset = CGQADataset(data_root, mode='val', transform=preprocess, split_file=split_file)

    train_sampler = CategoriesSampler(train_dataset.label, n_batch=train_episodes,
                                      n_cls=n_way, n_per=n_shot + n_query)
    train_loader = DataLoader(train_dataset, batch_sampler=train_sampler,
                              num_workers=0, pin_memory=False)

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    metrics = {'train_loss': [], 'val_acc': []}
    model.train()
    for i_batch, (data, _labels, indices) in enumerate(train_loader):
        data = data.to(device)
        data = data.view(n_way, n_shot + n_query, *data.shape[1:])
        support_imgs = data[:, :n_shot].contiguous().view(-1, *data.shape[2:])
        query_imgs = data[:, n_shot:].contiguous().view(-1, *data.shape[2:])

        # 样本位置索引（用于取文本/属性）；类别相对标签由 arange 生成
        indices = indices.view(n_way, n_shot + n_query)
        support_pos = indices[:, :n_shot].contiguous().view(-1)
        support_texts = train_dataset.get_texts(support_pos)
        support_labels = torch.arange(n_way).repeat_interleave(n_shot).to(device)
        query_labels = torch.arange(n_way).repeat_interleave(n_query).to(device)

        optimizer.zero_grad()
        logits, l_rec = model(support_imgs, support_texts, support_labels, query_imgs)
        # 式(13)：L = L_cls + λ_rec·L_rec
        loss = criterion(logits, query_labels) + lambda_rec * l_rec
        loss.backward()
        optimizer.step()
        metrics['train_loss'].append(loss.item())

        if (i_batch + 1) % 10 == 0:
            print(f'episode {i_batch + 1}/{train_episodes} | loss={loss.item():.4f} '
                  f'(cls={loss.item() - lambda_rec * l_rec.item():.4f}, rec={l_rec.item():.4f})')

        if (i_batch + 1) % val_freq == 0:
            acc, _ssa, _dsa, _hm = evaluate(model, val_dataset, n_way, n_shot, n_query,
                                            device, episodes=val_episodes)
            metrics['val_acc'].append(acc)
            print(f'  [val] acc={acc:.2f}%')
            model.train()

    # checkpoint 按设置命名，避免不同 n_way/k_shot 互相覆盖
    tag = f'{n_way}way{n_shot}shot'
    ckpt_path = os.path.join(log_dir, f'final_model_{tag}.pth')
    torch.save({'model_state_dict': model.state_dict(),
                'metrics': metrics,
                'n_way': n_way, 'n_shot': n_shot, 'n_query': n_query}, ckpt_path)
    with open(os.path.join(log_dir, f'metrics_{tag}.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    print(f'saved: {ckpt_path}')


if __name__ == '__main__':
    main()
