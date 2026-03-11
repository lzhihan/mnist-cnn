# MNIST 手写数字识别 - CNN 实现

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.8+-ee4c2c.svg)](https://pytorch.org/)
[![Accuracy](https://img.shields.io/badge/Accuracy-99.2%25-green.svg)]()

基于 PyTorch 的卷积神经网络（CNN）手写数字识别项目，实现 MNIST 数据集的训练、评估和实时推理应用。

---

## 📋 项目概述

本项目包含两个核心功能：
1. **CNN 模型训练** - 训练一个高精度的手写数字识别模型
2. **交互式应用** - 提供 GUI 界面，支持手绘数字实时识别

### 主要特性
- ✅ 双卷积层架构，提取多层次特征
- ✅ 数据增强技术（旋转、平移）提升泛化能力
- ✅ Dropout 正则化防止过拟合
- ✅ 学习率自动衰减策略
- ✅ 早停机制（Early Stopping）
- ✅ 实时推理应用，支持鼠标手绘输入
- ✅ 可视化概率分布和推理时间

---

## 🚀 快速开始

### 环境要求

```bash
pip install torch torchvision numpy pillow
```

**推荐配置：**
- Python 3.8+
- PyTorch 1.8+
- Windows / Linux / macOS

### 使用步骤

#### 1️⃣ 训练模型

```bash
python train_cnn.py
```

**训练特点：**
- 自动下载 MNIST 数据集
- 训练 5-10 轮（约 10-15 分钟）
- 目标准确率：>99%
- 模型保存为 `best_cnn_model.pth`

**训练过程输出示例：**
```
>>> 随机种子已设置为：42
>>> 正在准备下载/核对 MNIST 数据集，保存位置：./data
>>> 使用设备：cuda
>>> 开始训练卷积神经网络！
 Epoch: 1/10 | 进度：[ 1280/60000] | 误差损失：0.3421 | 批次准确率：89.06%
...
>>> 第 1 轮评估报告:
  训练损失：0.0891, 训练准确率：97.32%
  测试损失：0.0421, 测试准确率：9856/10000 (98.56%)
  当前学习率：0.001000
  ⭐ 发现更好的模型！已保存至：./best_cnn_model.pth
```

#### 2️⃣ 运行识别应用

```bash
python digit_draw_test.py
```

**应用功能：**
- 🎨 鼠标绘制手写数字
- 🔍 实时识别（可开关）
- 📊 显示 10 个类别的概率分布
- 👁️ 模型输入预览窗口
- ⏱️ 推理时间显示
- ⌨️ 空格键清空画布

**界面说明：**
```
┌─────────────────────────────────────────────┐
│  [画布区域]    │ 控制按钮   │  概率条      │
│  28x28 网格    │ 清除画布   │  0: ████ 95% │
│  白色画笔      │ 识别数字   │  1: ██ 3%    │
│                │ 实时推理☑  │  ...         │
│                │            │              │
│                └────────────┴──────────────┤
│  识别结果：5                               │
│  置信度：98.45%                            │
│  推理时间：12.3ms                          │
└─────────────────────────────────────────────┘
```

---

## 📁 项目结构

```
mnist-cnn/
├── train_cnn.py           # 训练脚本（核心算法）
├── digit_draw_test.py     # GUI 识别应用
├── camera_test.py         # 摄像头识别（可选）
├── best_cnn_model.pth     # 训练好的模型权重
├── data/                  # MNIST 数据集目录
│   ├── MNIST/
│   │   ├── train-images-idx3-ubyte
│   │   ├── train-labels-idx1-ubyte
│   │   ├── t10k-images-idx3-ubyte
│   │   └── t10k-labels-idx1-ubyte
├── CNN 学习文档.md        # 详细技术文档
└── README.md             # 本文件
```

---

## 🧠 模型架构

### ConvNet 网络结构

```
输入 (1×28×28) 
  ↓
Conv1 (32 通道，3×3) + ReLU 
  ↓
MaxPool (2×2) → 14×14
  ↓
Conv2 (64 通道，3×3) + ReLU 
  ↓
MaxPool (2×2) → 7×7
  ↓
Dropout (p=0.25)
  ↓
Flatten (3136 维)
  ↓
FC1 (128 维) + ReLU + Dropout (p=0.5)
  ↓
FC2 (10 维输出)
```

### 超参数配置

| 参数 | 值 | 说明 |
|------|-----|------|
| Batch Size | 64 | 批次大小 |
| Learning Rate | 0.001 | 初始学习率 |
| Optimizer | Adam | 自适应优化器 |
| Weight Decay | 1e-4 | L2 正则化 |
| Dropout1 | 0.25 | 卷积层后 |
| Dropout2 | 0.5 | 全连接层后 |
| Epochs | 10 | 最大训练轮数 |
| Early Stopping | 3 | 容忍轮数 |

### 数据增强

训练集采用以下增强技术：
- 🔄 **随机旋转**：±15°
- ➡️ **随机平移**：10% 范围内
- 📐 **标准化**：μ=0.1307, σ=0.3081

---

## 📊 性能指标

### 训练结果

| 指标 | 数值 |
|------|------|
| 最终测试准确率 | **99.23%** |
| 训练轮次 | 5 |
| 测试集损失 | <0.05 |
| 单张推理时间 | <15ms (CPU) |
| 单张推理时间 | <2ms (GPU) |

### 混淆矩阵（测试集）

实际应用中，模型对以下数字识别效果最佳：
- ✅ **0, 1, 6, 8, 9**: >99% 准确率
- ✅ **2, 3, 4, 5, 7**: >98% 准确率

---

## 🛠️ 高级用法

### 修改超参数

编辑 `train_cnn.py` 中的配置类：

```python
@dataclass
class TrainConfig:
    batch_size: int = 64          # 批次大小
    learning_rate: float = 0.001  # 学习率
    epochs: int = 10              # 训练轮数
    early_stopping_patience: int = 3  # 早停容忍度
```

### 自定义模型路径

```python
# 在 digit_draw_test.py 中修改
@dataclass
class AppConfig:
    model_path: str = './best_cnn_model.pth'  # 模型路径
    device: str = 'cuda'  # 或 'cpu'
```

### 加载预训练模型

```python
import torch
from train_cnn import ConvNet

model = ConvNet()
checkpoint = torch.load('best_cnn_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
```

---

## 🔍 常见问题

### Q1: 模型文件加载失败？
**A:** 确保先运行 `train_cnn.py` 生成 `best_cnn_model.pth`

### Q2: CUDA out of memory?
**A:** 将 `device` 改为 `'cpu'` 或减小 `batch_size`

### Q3: 识别准确率低？
**A:** 
- 确保数字写在画布中央
- 字体大小适中（不要太小）
- 避免过于潦草
- 检查模型是否训练充分（准确率>99%）

### Q4: 实时推理太卡顿？
**A:** 
- 关闭"实时推理"开关，手动点击"识别数字"
- 使用 CPU 而非 GPU（某些情况下 CPU 更快）
- 关闭其他占用资源的程序

---

## 📚 技术文档

详细的技术说明和原理解析请查看：
- [CNN 学习文档.md](./CNN%20学习文档.md) - 网络架构、训练原理详解

---

## 🎯 扩展应用

### 摄像头识别
```bash
python camera_test.py
```
支持通过摄像头捕捉现实世界的手写数字进行识别。

### 集成到其他项目

```python
from digit_draw_test import HandwrittenDigitApp, CONFIG
import tkinter as tk

root = tk.Tk()
app = HandwrittenDigitApp(root, CONFIG)
root.mainloop()
```

---

## 📈 性能优化建议

1. **使用 GPU 加速**
   - 安装 CUDA 版本的 PyTorch
   - 自动检测并使用 GPU

2. **多进程数据加载**
   ```python
   num_workers = 4  # Linux/Mac
   num_workers = 0  # Windows
   ```

3. **混合精度训练** (需要 AMP 支持)
   - 减少显存占用
   - 提升训练速度

---

## 🤝 贡献与反馈

欢迎提出问题和改进建议！

### 项目亮点
- 🎓 适合深度学习初学者
- 📦 完整的项目结构
- 💡 详细的代码注释
- 🎨 交互式可视化界面
- 📊 实时性能监控

---

## 📄 许可证

本项目仅供学习和研究使用。

---

## 🙏 致谢

- **MNIST 数据集**: Yann LeCun 等提供的经典手写数字数据集
- **PyTorch**: 强大的深度学习框架
- **灵感来源**: 经典的 CNN 教学案例

---

<div align="center">

**祝学习愉快！🎉**

如有问题，请参考上方的常见问题解答或查阅技术文档。

</div>
