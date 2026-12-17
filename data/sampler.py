import torch
import numpy as np

class CategoriesSampler:
    def __init__(self, label, n_batch, n_cls, n_per):
        """
        Args:
            label: 所有数据的标签列表 (dataset.label)
            n_batch: 训练的总 episode 数量 (即有多少个 batch)
            n_cls: N-way (多少类)
            n_per: K-shot + Q-query (每类多少张)
        """
        self.n_batch = n_batch
        self.n_cls = n_cls
        self.n_per = n_per

        label = np.array(label)             # 把标签转成numpy数组
        self.m_ind = []                     # 存储每个类别的索引列表

        unique_classes = np.unique(label)   # 找出所有类别

        """-------------------------------------------------------"""
        #对每个类别i
        for i in unique_classes:
            ind = np.argwhere(label == i).reshape(-1)   #找出所有属于这个类的图片索引
            ind = torch.from_numpy(ind)                 #转成 PyTorch 张量
            self.m_ind.append(ind)                      #放进m_ind列表

    def __len__(self):
        return self.n_batch

    def __iter__(self):
        for i_batch in range(self.n_batch):
            batch = []

            # 1. 随机挑选 n_cls 个类别
            classes = torch.randperm(len(self.m_ind))[:self.n_cls] #打乱所有类别顺序
                                                            # 取前N个（N = n_cls = way）

            # 2. 从选中的每个类别中挑选 n_per 张图片
            for c in classes:
                l = self.m_ind[c]  # 该类的所有图片索引
                # 如果图片不够，允许重复采样 (replacement=True)
                if len(l) < self.n_per:
                    pos = torch.randint(0, len(l), (self.n_per,))
                else:
                    pos = torch.randperm(len(l))[:self.n_per]
                batch.append(l[pos])

            # 3. 整理格式
            # 结果形状: (n_cls, n_per) -> 转置 -> 展平
            # 最终顺序: [Class1_img1, Class1_img2..., Class2_img1, Class2_img2...]
            batch = torch.stack(batch).view(-1)

            yield batch