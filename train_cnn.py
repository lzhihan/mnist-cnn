import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import os
import random
import numpy as np
from dataclasses import dataclass
from typing import Optional


# ==================== 随机种子设置 ====================
def set_seed(seed: int = 42):
    """固定随机种子，确保实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ==================== 超参数配置 ====================
@dataclass
class ModelConfig:
    """模型架构配置"""
    input_channels: int = 1
    conv1_out_channels: int = 32
    conv2_out_channels: int = 64
    kernel_size: int = 3
    padding: int = 1
    fc1_output_features: int = 128
    fc2_output_features: int = 10
    dropout1: float = 0.25
    dropout2: float = 0.5


@dataclass
class TrainConfig:
    """训练配置"""
    batch_size: int = 64
    test_batch_size: int = 1000
    learning_rate: float = 0.001
    epochs: int = 10
    weight_decay: float = 1e-4
    early_stopping_patience: int = 3  # 容忍多少轮不提升


@dataclass
class DataAugConfig:
    """数据增强配置"""
    rotation_degree: int = 15
    translate_ratio: tuple = (0.1, 0.1)
    mnist_mean: float = 0.1307
    mnist_std: float = 0.3081


@dataclass
class PathConfig:
    """路径配置"""
    model_save_path: str = './best_cnn_model.pth'
    dataset_dir: str = './data'


@dataclass
class LogConfig:
    """日志配置"""
    log_interval: int = 200
    seed: int = 42


# 实例化配置
MODEL_CFG = ModelConfig()
TRAIN_CFG = TrainConfig()
DATA_CFG = DataAugConfig()
PATH_CFG = PathConfig()
LOG_CFG = LogConfig()


# ==================== 模型定义 ====================
class ConvNet(nn.Module):
    def __init__(self, cfg: ModelConfig = MODEL_CFG):
        super(ConvNet, self).__init__()
        # 第一层卷积：提取边缘等基础特征
        self.conv1 = nn.Conv2d(cfg.input_channels, cfg.conv1_out_channels,
                               kernel_size=cfg.kernel_size, padding=cfg.padding)
        # 第二层卷积：提取更复杂的特征
        self.conv2 = nn.Conv2d(cfg.conv1_out_channels, cfg.conv2_out_channels,
                               kernel_size=cfg.kernel_size, padding=cfg.padding)
        # 最大池化层：压缩图像尺寸
        self.pool = nn.MaxPool2d(2, 2)
        # Dropout 层：随机丢弃神经元，防止模型过度死记硬背（过拟合）
        self.dropout1 = nn.Dropout(cfg.dropout1)

        # 自动计算全连接层输入维度（避免硬编码）
        self._fc_input_features = self._calculate_fc_input_features()

        # 全连接层
        self.fc1 = nn.Linear(self._fc_input_features, cfg.fc1_output_features)
        self.dropout2 = nn.Dropout(cfg.dropout2)
        self.fc2 = nn.Linear(cfg.fc1_output_features, cfg.fc2_output_features)

    def _calculate_fc_input_features(self) -> int:
        """自动计算展平后的特征维度"""
        # MNIST 输入是 28x28
        # 经过两次池化 (2x2): 28 -> 14 -> 7
        # 所以最终是 conv2_out_channels * 7 * 7
        return MODEL_CFG.conv2_out_channels * 7 * 7

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool(x)  # 变为 14x14

        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool(x)  # 变为 7x7

        x = self.dropout1(x)
        x = torch.flatten(x, 1)  # 展平操作
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return x


def get_transforms(data_cfg: DataAugConfig = DATA_CFG):
    """获取训练和测试的transforms"""
    transform_train = transforms.Compose([
        transforms.RandomRotation(data_cfg.rotation_degree),
        transforms.RandomAffine(0, translate=data_cfg.translate_ratio),
        transforms.ToTensor(),
        transforms.Normalize((data_cfg.mnist_mean,), (data_cfg.mnist_std,))
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((data_cfg.mnist_mean,), (data_cfg.mnist_std,))
    ])

    return transform_train, transform_test


def train_epoch(model, device, train_loader, optimizer, epoch: int,
                log_cfg: LogConfig = LOG_CFG, train_cfg: TrainConfig = TRAIN_CFG):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.cross_entropy(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += target.size(0)

        if batch_idx % log_cfg.log_interval == 0:
            current_accuracy = 100. * correct / total
            print(f' Epoch: {epoch}/{train_cfg.epochs} | '
                  f'进度：[{batch_idx * len(data):>5}/{len(train_loader.dataset)}] | '
                  f'误差损失：{loss.item():.4f} | '
                  f'批次准确率：{current_accuracy:.2f}%')

    avg_loss = total_loss / len(train_loader)
    train_accuracy = 100. * correct / total
    return avg_loss, train_accuracy


def evaluate(model, device, test_loader) -> tuple:
    """评估模型"""
    model.eval()
    test_loss = 0
    correct = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.cross_entropy(output, target, reduction='sum').item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    accuracy = 100. * correct / len(test_loader.dataset)
    return test_loss, accuracy, correct


def train_network():
    # 设置随机种子
    set_seed(LOG_CFG.seed)
    print(f">>> 随机种子已设置为：{LOG_CFG.seed}")

    # 强制将数据下载到当前工作目录的 ./data 文件夹中，不占用C 盘空间
    dataset_dir = os.path.abspath(PATH_CFG.dataset_dir)
    os.makedirs(dataset_dir, exist_ok=True)

    # 获取 transforms
    transform_train, transform_test = get_transforms()

    print(f">>> 正在准备下载/核对 MNIST 数据集，保存位置：{dataset_dir}")
    train_dataset = datasets.MNIST(dataset_dir, train=True, download=True,
                                   transform=transform_train)
    test_dataset = datasets.MNIST(dataset_dir, train=False, transform=transform_test)

    # 添加 num_workers 加速数据加载（Windows 下注意设为 0 或使用 spawn）
    num_workers = 0 if os.name == 'nt' else 4

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=TRAIN_CFG.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=TRAIN_CFG.test_batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    # 优先检测是不是有显卡加速，没有也没关系，这种小网络 CPU 也快
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> 使用设备：{device}")

    model = ConvNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=TRAIN_CFG.learning_rate,
                           weight_decay=TRAIN_CFG.weight_decay)

    # 学习率调度器：当验证集指标不提升时自动降低学习率
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2
    )

    print(f">>> 开始训练卷积神经网络！")
    print(">>> 过程可能需要几分钟，请耐心等待...")

    best_accuracy = 0.0
    patience_counter = 0

    for epoch in range(1, TRAIN_CFG.epochs + 1):
        # 训练
        train_loss, train_acc = train_epoch(model, device, train_loader,
                                            optimizer, epoch)

        # 评估
        test_loss, test_accuracy, correct = evaluate(model, device, test_loader)

        # 学习率调度
        scheduler.step(test_accuracy)

        # 获取当前学习率（使用get_last_lr() 方法）
        current_lr = scheduler.get_last_lr()[0]

        print(f'\n>>> 第 {epoch} 轮评估报告:')
        print(f'  训练损失：{train_loss:.4f}, 训练准确率：{train_acc:.2f}%')
        print(f'  测试损失：{test_loss:.4f}, 测试准确率：{correct}/10000 ({test_accuracy:.2f}%)')
        print(f'  当前学习率：{current_lr:.6f}')

        # 保存最佳模型
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            save_path = os.path.abspath(PATH_CFG.model_save_path)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'accuracy': test_accuracy,
                'config': {
                    'model': MODEL_CFG.__dict__,
                    'train': TRAIN_CFG.__dict__,
                    'data': DATA_CFG.__dict__
                }
            }, save_path)
            print(f'  ⭐ 发现更好的模型！已保存至：{save_path}')
            patience_counter = 0
        else:
            patience_counter += 1
            print(f'  当前不是最佳模型 (最佳：{best_accuracy:.2f}%)')

        # 早停检查
        if patience_counter >= TRAIN_CFG.early_stopping_patience:
            print(f'\n>>> 触发早停机制 (连续{TRAIN_CFG.early_stopping_patience}轮未提升)')
            print(f'>>> 提前结束训练！')
            break

        print()  # 空行分隔

    print(f"\n========================================")
    print(f" 训练完成！")
    print(f" 最佳测试准确率：{best_accuracy:.2f}%")
    print(f" 模型保存位置：{os.path.abspath(PATH_CFG.model_save_path)}")
    print(f"========================================")


if __name__ == '__main__':
    train_network()
