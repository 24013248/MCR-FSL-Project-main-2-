# -*- coding: utf-8 -*-
"""
C-GQA 少样本数据集（名词不相交划分版）。

- 类别 = 名词(obj)；属性(attr)作为辅助语义（与论文/权利要求一致）；
- 划分来自 datasets/C-GQA/obj_splits.json（train/val/test 名词完全不相交，已自检）；
- 图片的 (attr, obj) 由文件名解析（格式 "{gqa_id}-{n}-{attr}-{obj}.jpg"，
  与官方元数据 metadata_compositional-split-natural.t7 校验 100% 一致）；
- 文本模板: "a photo of a {obj}, which has {attr}"。
"""
import json
import os

from PIL import Image
from torch.utils.data import Dataset


def parse_filename(fname):
    """'1-2-orange-shirt.jpg' -> ('orange', 'shirt')；解析失败返回 None"""
    stem = fname.rsplit('.', 1)[0]
    parts = stem.rsplit('-', 2)
    if len(parts) == 3 and parts[1] and parts[2]:
        return parts[1].lower(), parts[2].lower()
    return None


class CGQADataset(Dataset):
    def __init__(self, root, mode='train', transform=None, split_file=None):
        self.root = root
        self.mode = mode
        self.images_dir = os.path.join(root, 'images')
        if split_file is None:
            split_file = os.path.join(root, 'obj_splits.json')
        with open(split_file, 'r', encoding='utf-8') as f:
            split_info = json.load(f)
        if mode not in split_info['splits']:
            raise ValueError(f'未知 mode: {mode}，可选 {list(split_info["splits"].keys())}')
        obj_set = set(split_info['splits'][mode])

        # 扫描 images/ 目录，按文件名解析 (attr, obj)，只保留本划分的名词
        self.obj_names = sorted(obj_set)
        obj_to_label = {o: i for i, o in enumerate(self.obj_names)}
        self.data = []    # (path, attr, obj)
        self.label = []   # 名词标签 0..n_classes-1
        for fname in os.listdir(self.images_dir):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            p = parse_filename(fname)
            if p is None or p[1] not in obj_set:
                continue
            self.data.append((os.path.join(self.images_dir, fname), p[0], p[1]))
            self.label.append(obj_to_label[p[1]])

        if len(self.data) == 0:
            raise ValueError(f'[{mode}] 未找到任何图片，请检查 {self.images_dir} 与 {split_file}')
        print(f'[CGQA-{mode}] 名词类={len(obj_set)}, 图片={len(self.data)}')

        self.transform = transform

    @property
    def n_classes(self):
        return len(self.obj_names)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        """返回 (图像, 类别标签, 样本位置索引 i)"""
        path, _attr, _obj = self.data[i]
        image = Image.open(path).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        return image, self.label[i], i

    # ---- 语义/属性辅助接口 ----
    def get_attr(self, i):
        """第 i 个样本的属性词"""
        return self.data[int(i)][1]

    def get_obj(self, i):
        """第 i 个样本的名词"""
        return self.data[int(i)][2]

    def get_text(self, i):
        """第 i 个样本的文本描述（含属性）：a photo of a {obj}, which has {attr}"""
        _path, attr, obj = self.data[int(i)]
        return f'a photo of a {obj}, which has {attr}'

    def get_texts(self, indices):
        return [self.get_text(int(i)) for i in indices]
