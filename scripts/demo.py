import os
import sys
import torch
import yaml

# 1. 路径修复：确保能引用到上一级目录的 modules
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from models.complete_model import MCR_FSL_Model


def run_demo():
    print("=== 开始模型流程验证 (Sanity Check) ===")

    # 1. 模拟配置
    config = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'feature_dim': 512,
        'n_way': 5,
        'n_shot': 1,
        'n_query': 15
    }
    device = config['device']
    print(f"运行设备: {device}")

    # 2. 初始化模型
    print("正在初始化 MCR_FSL_Model...")
    try:
        model = MCR_FSL_Model(config).to(device)
        model.eval()  # 验证模式
        print("✅ 模型初始化成功")
    except Exception as e:
        print(f"❌ 模型初始化失败: {e}")
        return

    # 3. 构造模拟数据 (5-way, 1-shot, 15-query)
    n_way = config['n_way']
    n_shot = config['n_shot']
    n_query = config['n_query']

    # 支持集: 5类 * 1张 = 5张
    # 查询集: 5类 * 15张 = 75张
    total_support = n_way * n_shot
    total_query = n_way * n_query

    print(f"构造假数据: N_Way={n_way}, K_Shot={n_shot}, N_Query={n_query}")

    # 模拟图像输入 [Batch, 3, 224, 224]
    fake_support_imgs = torch.randn(total_support, 3, 224, 224).to(device)
    fake_query_imgs = torch.randn(total_query, 3, 224, 224).to(device)

    # 模拟文本输入 (对应支持集的类别描述)
    # 这里假设每个支持集样本都有一个对应的文本
    fake_support_texts = [f"a photo of class {i}" for i in range(n_way) for _ in range(n_shot)]

    # 模拟标签 (用于分类器计算原型)
    # [0, 1, 2, 3, 4] (如果 n_shot > 1 则是 [0,0, 1,1 ...])
    fake_support_labels = torch.arange(n_way).repeat_interleave(n_shot).to(device)

    # 4. 前向传播
    print("正在执行前向传播...")
    try:
        with torch.no_grad():
            logits = model(fake_support_imgs, fake_support_texts, fake_support_labels, fake_query_imgs)

        print("✅ 前向传播成功")
        print(f"输出 Logits 形状: {logits.shape}")

        expected_shape = (total_query, n_way)
        if logits.shape == expected_shape:
            print(f"✅ 形状校验通过: {logits.shape} (预期: {expected_shape})")
        else:
            print(f"❌ 形状校验失败: 预期 {expected_shape}, 实际 {logits.shape}")

    except Exception as e:
        print(f"❌ 前向传播过程中报错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_demo()