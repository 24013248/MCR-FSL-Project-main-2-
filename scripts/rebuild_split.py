# -*- coding: utf-8 -*-
"""
重建 C-GQA 少样本划分（名词不相交版）。

- 以"名词(obj)"为类别，属性(attr)作为辅助语义（与论文/权利要求一致）；
- 只保留图片数 >= min_images 的名词类（默认 20 = K5+Q15）；
- 按名词做 train/val/test 不相交划分（默认 70/15/15，固定随机种子）；
- 输出 datasets/C-GQA/split_index.json，并打印划分统计与自检结果。

用法: python scripts/rebuild_split.py [--min-images 20] [--ratios 0.7,0.15,0.15] [--seed 42]
"""
import argparse, json, os, random
from collections import Counter, defaultdict

IMG_DIR = r'D:\AAAexperiment\MCR-FSL-Project-main(2)\datasets\C-GQA\images'
OUT = r'D:\AAAexperiment\MCR-FSL-Project-main(2)\datasets\C-GQA\split_index.json'


def parse_filename(fname):
    stem = fname.rsplit('.', 1)[0]
    parts = stem.rsplit('-', 2)
    if len(parts) == 3 and parts[1] and parts[2]:
        return parts[1].lower(), parts[2].lower()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--min-images', type=int, default=20)
    ap.add_argument('--ratios', type=str, default='0.7,0.15,0.15')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    ratios = [float(x) for x in args.ratios.split(',')]
    assert abs(sum(ratios) - 1.0) < 1e-6 and all(r > 0 for r in ratios)

    files = [f for f in os.listdir(IMG_DIR)
             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    by_obj = defaultdict(list)
    for f in files:
        p = parse_filename(f)
        if p:
            by_obj[p[1]].append((f, p[0], p[1]))

    print(f'可解析图片: {len(files)}, 名词类: {len(by_obj)}')

    # 过滤
    kept = {o: v for o, v in by_obj.items() if len(v) >= args.min_images}
    print(f'图片数>={args.min_images} 的名词类: {len(kept)}')

    objs = sorted(kept.keys())
    rng = random.Random(args.seed)
    rng.shuffle(objs)
    n = len(objs)
    i1 = round(n * ratios[0])
    i2 = round(n * (ratios[0] + ratios[1]))
    obj_split = {
        'train': set(objs[:i1]),
        'val': set(objs[i1:i2]),
        'test': set(objs[i2:]),
    }

    # 自检：名词不相交
    assert not (obj_split['train'] & obj_split['val'])
    assert not (obj_split['train'] & obj_split['test'])
    assert not (obj_split['val'] & obj_split['test'])

    out = {}
    stats = {}
    for split, oset in obj_split.items():
        entries = []
        n_img = 0
        n_pair = set()
        n_attr = set()
        for o in sorted(oset):
            for (f, a, obj) in kept[o]:
                entries.append({'image': f, 'attr': a, 'obj': obj})
                n_img += 1
                n_pair.add((a, obj))
                n_attr.add(a)
        out[split] = entries
        stats[split] = (len(oset), len(n_pair), len(n_attr), n_img)
        print(f'{split}: 名词类={len(oset)}, 词对={len(n_pair)}, 属性={len(n_attr)}, 图片={n_img}')

    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False)
    print(f'\n已写出: {OUT}')

    # 名词内属性多样性（测试集 SSA/DSA 前提）
    test_attr_sets = defaultdict(set)
    for e in out['test']:
        test_attr_sets[e['obj']].add(e['attr'])
    multi = sum(1 for v in test_attr_sets.values() if len(v) > 1)
    print(f'test 名词类={len(test_attr_sets)}, 其中多属性名词={multi}（SSA/DSA 评估可用）')


if __name__ == '__main__':
    main()
