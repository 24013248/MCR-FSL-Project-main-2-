# -*- coding: utf-8 -*-
"""临时冒烟测试：验证模型能否初始化并前向。"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from models.complete_model import MCR_FSL_Model

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device={device}')
    t0 = time.time()
    model = MCR_FSL_Model({'device': device, 'feature_dim': 512, 'n_heads': 8, 'memory_alpha': 0.9}).to(device)
    print(f'model init ok ({time.time()-t0:.1f}s)')
    model.train()

    n_way, n_shot, n_query = 5, 5, 15
    s_imgs = torch.randn(n_way*n_shot, 3, 224, 224).to(device)
    q_imgs = torch.randn(n_way*n_query, 3, 224, 224).to(device)
    s_texts = [f'a photo of a obj{i}, which has attr{i}' for i in range(n_way) for _ in range(n_shot)]
    s_labels = torch.arange(n_way).repeat_interleave(n_shot).to(device)

    t0 = time.time()
    logits, l_rec = model(s_imgs, s_texts, s_labels, q_imgs)
    print(f'forward ok ({time.time()-t0:.1f}s)')
    print('logits shape:', tuple(logits.shape), '(expect', (n_way*n_query, n_way), ')')
    print('l_rec:', float(l_rec))
    assert logits.shape == (n_way*n_query, n_way), 'logits shape mismatch'
    print('SMOKE TEST PASSED')

if __name__ == '__main__':
    main()
