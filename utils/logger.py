# utils/logger.py
import os
import json
import torch
from datetime import datetime
import matplotlib.pyplot as plt


class Logger:
    """训练日志记录器"""

    def __init__(self, log_dir='logs'):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        # 创建子目录
        self.checkpoint_dir = os.path.join(log_dir, 'checkpoints')
        self.figure_dir = os.path.join(log_dir, 'figures')
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.figure_dir, exist_ok=True)

        # 初始化日志文件
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_file = os.path.join(log_dir, f'training_{timestamp}.log')
        self.metrics_file = os.path.join(log_dir, f'metrics_{timestamp}.json')

        self.metrics = {'train_loss': [], 'val_acc': []}

    def log(self, message):
        """记录日志"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_message = f'[{timestamp}] {message}'
        print(log_message)

        with open(self.log_file, 'a') as f:
            f.write(log_message + '\n')

    def save_checkpoint(self, epoch, model, optimizer, filename=None):
        """保存检查点"""
        if filename is None:
            filename = f'epoch_{epoch:03d}.pth'

        checkpoint_path = os.path.join(self.checkpoint_dir, filename)

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': self.metrics
        }

        torch.save(checkpoint, checkpoint_path)
        self.log(f'Checkpoint saved: {checkpoint_path}')

    def update_metrics(self, train_loss=None, val_acc=None):
        """更新指标"""
        if train_loss is not None:
            self.metrics['train_loss'].append(train_loss)
        if val_acc is not None:
            self.metrics['val_acc'].append(val_acc)

        # 保存到文件
        with open(self.metrics_file, 'w') as f:
            json.dump(self.metrics, f, indent=2)

    def plot_metrics(self):
        """绘制训练曲线"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # 绘制损失曲线
        ax1.plot(self.metrics['train_loss'])
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Loss')
        ax1.grid(True)

        # 绘制准确率曲线
        ax2.plot(self.metrics['val_acc'])
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Validation Accuracy')
        ax2.grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(self.figure_dir, 'training_curves.png'))
        plt.close()