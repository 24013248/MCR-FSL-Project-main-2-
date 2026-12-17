# -*- coding: utf-8 -*-
"""测试脚本：top-1 准确率 + SSA/DSA/HM（多元属性评估）。"""
import argparse
import os
import sys

import torch
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.complete_model import MCR_FSL_Model
from data.dataset import CGQADataset
from utils.eval import evaluate


def _resolve(root_dir, path):
    if path and not os.path.isabs(path):
        return os.path.join(root_dir, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None)
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--episodes', type=int, default=None)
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
    episodes = args.episodes or train_cfg.get('test_episodes', 200)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    data_root = _resolve(root_dir, data_cfg.get('root', 'datasets/C-GQA'))
    split_file = _resolve(root_dir, data_cfg.get('split_file'))

    model = MCR_FSL_Model({
        'device': device,
        'feature_dim': model_cfg.get('feature_dim', 512),
        'n_heads': model_cfg.get('n_heads', 8),
        'memory_alpha': mem_cfg.get('alpha', 0.9),
    }).to(device)
    preprocess = model.extractor.preprocess

    test_dataset = CGQADataset(data_root, mode='test', transform=preprocess, split_file=split_file)

    # 默认加载与当前设置匹配的 checkpoint（也可用 --checkpoint 手动指定）
    tag = f'{n_way}way{n_shot}shot'
    ckpt = args.checkpoint or _resolve(root_dir,
                                       os.path.join(train_cfg.get('log_dir', 'logs'),
                                                    f'final_model_{tag}.pth'))
    if os.path.exists(ckpt):
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state['model_state_dict'])
        print(f'loaded: {ckpt}')
    else:
        print(f'!! 未找到 checkpoint {ckpt}，使用随机权重（仅冒烟测试）')

    acc, ssa, dsa, hm = evaluate(model, test_dataset, n_way, n_shot, n_query, device,
                                 episodes=episodes, with_ssa_dsa=True)
    print(f'Test({episodes} episodes): acc={acc:.2f}%  SSA={ssa:.2f}%  DSA={dsa:.2f}%  HM={hm:.2f}%')


if __name__ == '__main__':
    main()
