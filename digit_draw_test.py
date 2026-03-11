import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageTk
import os
from dataclasses import dataclass
from typing import Optional
import time


# ==================== 配置管理 ====================
@dataclass
class AppConfig:
    """应用配置"""
    # 画布配置
    canvas_size: int = 28
    display_size: int = 420
    brush_width: int = 2
    point_radius: int = 1

    # 模型配置
    model_path: str = './best_cnn_model.pth'
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 预处理配置
    mnist_mean: float = 0.1307
    mnist_std: float = 0.3081
    roi_scale: int = 20
    min_roi_area: int = 10

    # 预览配置
    preview_size: int = 140

    # 性能优化
    inference_delay: float = 0.1  # 推理延迟（秒），防止过于频繁
    enable_realtime: bool = True

    # UI 配置
    show_grid: bool = True
    grid_color_major: str = '#666666'
    grid_color_minor: str = '#444444'


CONFIG = AppConfig()


# ==================== 模型定义 ====================
class ConvNet(nn.Module):
    def __init__(self):
        super(ConvNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return x


class HandwrittenDigitApp:
    def __init__(self, root, cfg: AppConfig = CONFIG):
        self.root = root
        self.root.title("手写数字识别 - 28x28 实时推理")
        self.cfg = cfg

        # 性能优化：上次推理时间
        self.last_inference_time = 0
        
        # 实时推理开关（提前初始化）
        self.realtime_enabled = cfg.enable_realtime

        # 加载模型
        self.device = torch.device(cfg.device)
        self.model = ConvNet().to(self.device)

        # 先创建基本 UI，再加载模型，避免加载失败时界面空白
        self._create_basic_ui()
        
        if not self.load_model():
            # 模型加载失败，但保持界面可操作
            return

        # 计算缩放因子
        self.scale_factor = cfg.display_size / cfg.canvas_size

        # 创建画布区域
        self.setup_canvas()

        # 创建控制按钮区域
        self.setup_controls()

        # 创建结果显示区域
        self.setup_result_display()

        # 创建概率条区域
        self.setup_probability_bars()

        # 初始化绘图工具
        self.last_x: Optional[float] = None
        self.last_y: Optional[float] = None
        self.image = Image.new('RGB', (cfg.canvas_size, cfg.canvas_size), 'black')
        self.draw = ImageDraw.Draw(self.image)

    def _create_basic_ui(self):
        """创建基本 UI 框架"""
        # 创建主框架
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(padx=20, pady=20)
        
        # 创建结果显示区域（提前创建，避免模型加载失败时访问未定义属性）
        self.result_frame = ttk.LabelFrame(self.main_frame, text="识别结果", padding=10)
        self.result_frame.grid(row=1, column=0, columnspan=2, sticky='ew', padx=10, pady=10)

        self.prediction_text = tk.StringVar(value="等待模型加载...")
        self.prediction_label = tk.Label(
            self.result_frame,
            textvariable=self.prediction_text,
            font=("Arial", 24, "bold"),
            fg="blue"
        )
        self.prediction_label.pack()

        self.confidence_var = tk.StringVar()
        self.confidence_var.set("")
        self.confidence_label = tk.Label(
            self.result_frame,
            textvariable=self.confidence_var,
            font=("Arial", 12),
            fg="green"
        )
        self.confidence_label.pack()

        # 推理时间显示
        self.inference_time_var = tk.StringVar()
        self.inference_time_var.set("")
        self.inference_time_label = tk.Label(
            self.result_frame,
            textvariable=self.inference_time_var,
            font=("Arial", 10),
            fg="#888888"
        )
        self.inference_time_label.pack()

    def load_model(self) -> bool:
        """加载模型权重"""
        try:
            # 使用绝对路径
            model_path = os.path.abspath(self.cfg.model_path)

            if not os.path.exists(model_path):
                messagebox.showerror(
                    "错误",
                    f"模型文件不存在：{model_path}\n请先运行 train_cnn.py 训练模型"
                )
                self.prediction_text.set("模型加载失败")
                self.confidence_var.set("请先训练模型")
                return False

            # 加载完整的检查点
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
            
            # 检查是否是完整检查点格式
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                # 从检查点中提取模型权重
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print(f">>> 模型加载成功：{model_path}")
                print(f">>> 训练轮次：{checkpoint.get('epoch', 'N/A')}, 准确率：{checkpoint.get('accuracy', 'N/A')}%")
            else:
                # 直接是模型权重格式
                self.model.load_state_dict(checkpoint)
                print(f">>> 模型加载成功：{model_path}")
            
            self.model.eval()
            self.prediction_text.set("等待输入...")
            return True

        except Exception as e:
            error_msg = f"无法加载模型权重：{str(e)}"
            messagebox.showerror("错误", error_msg)
            print(f"错误：{e}")
            self.prediction_text.set("模型加载失败")
            self.confidence_var.set(str(e))
            return False

    def setup_canvas(self):
        """设置画布"""
        self.canvas = tk.Canvas(
            self.main_frame,
            width=self.cfg.display_size,
            height=self.cfg.display_size,
            bg='black',
            highlightthickness=2,
            highlightbackground='green'
        )
        self.canvas.grid(row=0, column=0, padx=10, pady=10)

        # 绑定鼠标事件
        self.canvas.bind("<Button-1>", self.on_mouse_press)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_release)

        # 绑定键盘事件
        self.root.bind("<space>", lambda e: self.clear_canvas())

        # 绘制网格
        if self.cfg.show_grid:
            self.draw_grid()

    def setup_controls(self):
        """设置控制按钮"""
        self.button_frame = ttk.Frame(self.main_frame)
        self.button_frame.grid(row=0, column=1, padx=10, sticky='n')

        # 清除按钮
        self.clear_btn = ttk.Button(
            self.button_frame,
            text="清除画布 (Space)",
            command=self.clear_canvas,
            width=18
        )
        self.clear_btn.pack(pady=5)

        # 预测按钮
        self.predict_btn = ttk.Button(
            self.button_frame,
            text="识别数字",
            command=self.predict,
            width=18
        )
        self.predict_btn.pack(pady=5)

        # 实时推理开关
        self.realtime_var = tk.BooleanVar(value=self.realtime_enabled)
        self.realtime_check = ttk.Checkbutton(
            self.button_frame,
            text="实时推理",
            variable=self.realtime_var,
            command=self.toggle_realtime
        )
        self.realtime_check.pack(pady=5)

        # 操作提示
        self.hint_label = tk.Label(
            self.button_frame,
            text="\n提示：\n• 鼠标左键绘制\n• 空格键清空",
            font=("Arial", 9),
            fg="#666666",
            justify="left"
        )
        self.hint_label.pack(pady=10)

    def setup_result_display(self):
        """设置结果显示"""
        self.result_frame = ttk.LabelFrame(self.main_frame, text="识别结果", padding=10)
        self.result_frame.grid(row=1, column=0, columnspan=2, sticky='ew', padx=10, pady=10)

        self.prediction_text = tk.StringVar(value="等待输入...")
        self.prediction_label = tk.Label(
            self.result_frame,
            textvariable=self.prediction_text,
            font=("Arial", 24, "bold"),
            fg="blue"
        )
        self.prediction_label.pack()

        self.confidence_var = tk.StringVar()
        self.confidence_label = tk.Label(
            self.result_frame,
            textvariable=self.confidence_var,
            font=("Arial", 12),
            fg="green"
        )
        self.confidence_label.pack()

        # 推理时间显示
        self.inference_time_var = tk.StringVar()
        self.inference_time_label = tk.Label(
            self.result_frame,
            textvariable=self.inference_time_var,
            font=("Arial", 10),
            fg="#888888"
        )
        self.inference_time_label.pack()

    def setup_probability_bars(self):
        """设置概率条"""
        self.prob_frame = ttk.LabelFrame(self.main_frame, text="各类别概率", padding=10)
        self.prob_frame.grid(row=0, column=2, padx=10, sticky='n')

        self.prob_bars = []
        self.prob_labels = []
        for i in range(10):
            frame = ttk.Frame(self.prob_frame)
            frame.pack(fill='x', pady=2)

            label = tk.Label(frame, text=str(i), width=2, anchor='w')
            label.pack(side='left')

            bar = ttk.Progressbar(frame, length=150, mode='determinate')
            bar.pack(side='left', padx=5)

            value_label = tk.Label(frame, text="0.0%", width=6, anchor='w')
            value_label.pack(side='left')

            self.prob_bars.append(bar)
            self.prob_labels.append(value_label)

        # 预览区域
        self.preview_frame = ttk.LabelFrame(self.prob_frame, text="模型输入预览", padding=5)
        self.preview_frame.pack(fill='x', pady=10)

        self.preview_canvas = tk.Canvas(
            self.preview_frame,
            width=self.cfg.preview_size,
            height=self.cfg.preview_size,
            bg='black',
            highlightthickness=1,
            highlightbackground='green'
        )
        self.preview_canvas.pack(pady=5)

    def draw_grid(self):
        """绘制 28x28 网格"""
        pixel_size = self.scale_factor

        for i in range(29):
            x = i * pixel_size
            color = self.cfg.grid_color_major if i % 7 == 0 else self.cfg.grid_color_minor
            self.canvas.create_line(x, 0, x, self.cfg.display_size, fill=color, width=1)

        for i in range(29):
            y = i * pixel_size
            color = self.cfg.grid_color_major if i % 7 == 0 else self.cfg.grid_color_minor
            self.canvas.create_line(0, y, self.cfg.display_size, y, fill=color, width=1)

    def on_mouse_press(self, event: tk.Event):
        """鼠标按下"""
        self.last_x = event.x
        self.last_y = event.y

        x_scaled = int(event.x / self.scale_factor)
        y_scaled = int(event.y / self.scale_factor)

        radius = self.cfg.point_radius
        self.draw.ellipse(
            [(x_scaled - radius, y_scaled - radius),
             (x_scaled + radius, y_scaled + radius)],
            fill='white',
            outline='white'
        )

        display_radius = int(radius * self.scale_factor)
        self.canvas.create_oval(
            event.x - display_radius, event.y - display_radius,
            event.x + display_radius, event.y + display_radius,
            fill='white',
            outline='white'
        )

        if self.realtime_enabled:
            self.predict()

    def on_mouse_drag(self, event: tk.Event):
        """鼠标拖动"""
        if self.last_x is None or self.last_y is None:
            return

        x = int(event.x / self.scale_factor)
        y = int(event.y / self.scale_factor)
        last_x_scaled = int(self.last_x / self.scale_factor)
        last_y_scaled = int(self.last_y / self.scale_factor)

        distance = ((x - last_x_scaled) ** 2 + (y - last_y_scaled) ** 2) ** 0.5

        if distance > 1:
            steps = int(distance * 2)
            for i in range(1, steps + 1):
                ratio = i / steps
                interp_x = int(last_x_scaled + (x - last_x_scaled) * ratio)
                interp_y = int(last_y_scaled + (y - last_y_scaled) * ratio)

                point_radius = self.cfg.point_radius
                self.draw.ellipse(
                    [(interp_x - point_radius, interp_y - point_radius),
                     (interp_x + point_radius, interp_y + point_radius)],
                    fill='white',
                    outline='white'
                )

        self.draw.line(
            [(last_x_scaled, last_y_scaled), (x, y)],
            fill='white',
            width=self.cfg.brush_width
        )

        self.canvas.create_line(
            self.last_x, self.last_y, event.x, event.y,
            fill='white',
            width=int(self.cfg.brush_width * self.scale_factor),
            capstyle=tk.ROUND,
            smooth=True
        )

        self.last_x = event.x
        self.last_y = event.y

        # 带防抖的实时推理
        if self.realtime_enabled:
            current_time = time.time()
            if current_time - self.last_inference_time > self.cfg.inference_delay:
                self.predict()
                self.last_inference_time = current_time

    def on_mouse_release(self, event: tk.Event):
        """鼠标松开"""
        self.last_x = None
        self.last_y = None

        if self.realtime_enabled:
            self.predict()

    def toggle_realtime(self):
        """切换实时推理开关"""
        self.realtime_enabled = self.realtime_var.get()
        status = "开启" if self.realtime_enabled else "关闭"
        print(f">>> 实时推理已{status}")

    def clear_canvas(self):
        """清除画布"""
        self.canvas.delete("all")
        if self.cfg.show_grid:
            self.draw_grid()

        self.image = Image.new('RGB',
                               (self.cfg.canvas_size, self.cfg.canvas_size),
                               'black')
        self.draw = ImageDraw.Draw(self.image)
        self.last_x = None
        self.last_y = None

        self.prediction_text.set("等待输入...")
        self.confidence_var.set("")
        self.inference_time_var.set("")

        for i in range(10):
            self.prob_bars[i]['value'] = 0
            self.prob_labels[i].config(text="0.0%")

        self.preview_canvas.delete("all")

    def preprocess_image(self) -> torch.Tensor:
        """预处理图像"""
        img = self.image.convert('L')
        img_array = np.array(img)

        non_zero_pixels = np.argwhere(img_array > 0)

        if len(non_zero_pixels) == 0:
            return torch.zeros(1, 1, 28, 28)

        y_min, x_min = non_zero_pixels.min(axis=0)
        y_max, x_max = non_zero_pixels.max(axis=0)

        w = x_max - x_min + 1
        h = y_max - y_min + 1

        if w * h < self.cfg.min_roi_area:
            return torch.zeros(1, 1, 28, 28)

        roi = img_array[y_min:y_max + 1, x_min:x_max + 1]

        if w > h:
            scale = self.cfg.roi_scale / w
            new_w = self.cfg.roi_scale
            new_h = max(1, int(h * scale))
        else:
            scale = self.cfg.roi_scale / h
            new_h = self.cfg.roi_scale
            new_w = max(1, int(w * scale))

        roi_pil = Image.fromarray(roi.astype(np.uint8))
        resized_pil = roi_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
        resized = np.array(resized_pil)

        final_canvas = np.zeros((28, 28), dtype=np.float32)
        x_offset = (28 - new_w) // 2
        y_offset = (28 - new_h) // 2
        final_canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized.astype(np.float32)

        img_float = final_canvas / 255.0
        img_norm = (img_float - self.cfg.mnist_mean) / self.cfg.mnist_std

        tensor = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0)
        return tensor

    def update_preview(self, tensor: torch.Tensor):
        """更新预览"""
        try:
            img_array = tensor.squeeze().numpy()

            img_display = img_array * self.cfg.mnist_std + self.cfg.mnist_mean
            img_display = np.clip(img_display, 0, 1)

            img_pil = Image.fromarray((img_display * 255).astype(np.uint8), mode='L')
            img_resized = img_pil.resize(
                (self.cfg.preview_size, self.cfg.preview_size),
                Image.Resampling.LANCZOS
            )

            self.preview_photo = ImageTk.PhotoImage(img_resized)

            self.preview_canvas.delete("all")
            self.preview_canvas.create_image(
                self.cfg.preview_size // 2,
                self.cfg.preview_size // 2,
                image=self.preview_photo,
                anchor='center'
            )
        except Exception as e:
            print(f"预览更新失败：{e}")

    def predict(self):
        """进行预测"""
        start_time = time.time()

        try:
            # 预处理
            input_tensor = self.preprocess_image()
            
            # 更新预览（使用 CPU 张量）
            self.update_preview(input_tensor)
            
            # 将输入张量移动到模型所在设备
            input_tensor = input_tensor.to(self.device)

            # 推理
            with torch.no_grad():
                output = self.model(input_tensor)
                probabilities = F.softmax(output, dim=1)
                confidence, predicted = torch.max(probabilities, 1)

                pred_digit = predicted.item()
                conf_value = confidence.item()
                prob_array = probabilities.squeeze().cpu().numpy()  # 移回 CPU 用于显示

            elapsed = time.time() - start_time

            self.prediction_text.set(f"识别结果：{pred_digit}")
            self.confidence_var.set(f"置信度：{conf_value:.2%}")
            self.inference_time_var.set(f"推理时间：{elapsed * 1000:.1f}ms")

            if conf_value > 0.8:
                self.prediction_label.config(fg="green")
            elif conf_value > 0.5:
                self.prediction_label.config(fg="orange")
            else:
                self.prediction_label.config(fg="red")

            for i in range(10):
                prob_percent = prob_array[i] * 100
                self.prob_bars[i]['value'] = prob_percent
                self.prob_labels[i].config(text=f"{prob_percent:.1f}%")

        except Exception as e:
            self.prediction_text.set(f"预测出错：{str(e)}")
            self.confidence_var.set("")


def main():
    root = tk.Tk()
    app = HandwrittenDigitApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
