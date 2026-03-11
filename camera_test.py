import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# 导入CNN模型架构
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


def preprocess_image_for_mnist(roi):
    """
    灰度手写数字提取与修正算法：
    1. 寻找最大的连通区域（即笔迹所在的那个字）
    2. 将那个字紧凑地剪切下来（Bounding Box）
    3. 缩放到 20x20 像素（保留原始长宽比）
    4. 放置到 28x28 的正中央（Padding）
    """

    # --- 第一步：图像二值化与去噪 ---
    # 转灰度
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # 高斯模糊，抹平纸张纹理
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    # 自适应阈值：把字从背景里扣出来（黑底白字）
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 21, 10)

    # --- 第二步：寻找数字主体 ---
    # 查找所有白色轮廓
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 准备一块空的 28x28 黑布作为最终结果
    final_canvas = np.zeros((28, 28), dtype=np.uint8)

    # 如果没找到任何轮廓，直接返回全黑
    if not contours:
        return torch.zeros(1, 1, 28, 28)

    # 找到面积最大的轮廓（假设是数字）
    c = max(contours, key=cv2.contourArea)

    # 如果最大轮廓太小（比如只是个噪点），忽略
    if cv2.contourArea(c) < 50:
        return torch.zeros(1, 1, 28, 28)

    # 获取该数字的边框坐标
    x, y, w, h = cv2.boundingRect(c)

    # 提取纯数字的 ROI
    digit = thresh[y:y + h, x:x + w]

    # --- 第三步：标准化尺寸 (Scale to fit 20x20 box) ---
    # 计算缩放比例，让长边(无论是宽还是高)变成 20 像素
    if w > h:
        scale = 20.0 / w
        new_w = 20
        # 确保缩放后至少保留1个像素高度，避免 float->int 丢失
        new_h = max(1, int(h * scale))
    else:
        scale = 20.0 / h
        new_h = 20
        # 确保缩放后至少保留1个像素宽度
        new_w = max(1, int(w * scale))

    # 缩放数字图像
    if new_w > 0 and new_h > 0 and digit.size > 0:
        resized_digit = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        # 如果计算出错，返回空黑布
        return torch.zeros(1, 1, 28, 28)

    # --- 第四步：居中放置 (Center in 28x28 box) ---
    # 计算贴图位置，使其在 28x28 中居中
    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    final_canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized_digit

    # --- 第五步：转为 PyTorch 需要的 Tensor ---
    # 归一化 0~1
    img_float = final_canvas.astype(np.float32) / 255.0

    # 标准化 (减均值除方差，与训练时保持一致)
    img_norm = (img_float - 0.1307) / 0.3081

    # 增加维度 (Batch_Size, Channel, Height, Width) -> (1, 1, 28, 28)
    tensor = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0)

    return tensor


def main():
    print(">>> 正在加载 CNN 模型...")

    device = torch.device("cpu")  # 推理用 CPU 足够快
    model = ConvNet().to(device)

    # 加载刚才训练好的权重
    try:
        model.load_state_dict(torch.load("best_cnn_model.pth", map_location=device))
        model.eval()
        print(">>> 模型加载成功！")
    except Exception as e:
        print(f"FAILED: 无法加载模型权重. {e}")
        return

    # 尝试打开第一个摄像头，如果失败则尝试DirectShow后端
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        # 如果 DSHOW 也不行，尝试默认
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("错误：无法打开摄像头。请检查权限或设备连接。")
        return

    print(">>> 按 'q' 退出，按 'f' 翻转镜像")
    is_flipped = True

    while True:
        ret, frame = cap.read()
        if not ret:
            print("警告：无法获取视频帧，正在重试...")
            continue

        if is_flipped:
            frame = cv2.flip(frame, 1)

        # 绘制 280x280 的取景框
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        box_size = 280
        x1, y1 = cx - box_size // 2, cy - box_size // 2
        x2, y2 = cx + box_size // 2, cy + box_size // 2

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # 截取 ROI (注意避开绿色边框，缩进 5 像素)
        margin = 5
        roi = frame[y1 + margin: y2 - margin, x1 + margin: x2 - margin]

        if roi.size > 0:
            # 预处理
            tensor_input = preprocess_image_for_mnist(roi)

            # 推理
            with torch.no_grad():
                output = model(tensor_input)
                prob = F.softmax(output, dim=1)
                conf, pred = torch.max(prob, 1)

                label = pred.item()
                confidence = conf.item()

            # 显示结果
            text = f"CNN: {label} ({confidence:.1%})"
            color = (0, 255, 0) if confidence > 0.8 else (0, 0, 255)
            cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

            # 为了调试，把送进网络的那个 28x28 小图显示出来看
            # 把它反归一化回去方便显示
            debug_img = tensor_input.squeeze().numpy() * 0.3081 + 0.1307
            debug_img = np.clip(debug_img * 255, 0, 255).astype(np.uint8)
            debug_view = cv2.resize(debug_img, (140, 140), interpolation=cv2.INTER_NEAREST)
            cv2.imshow("Network Input", debug_view)

        cv2.imshow("Smart Camera", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('f'):
            is_flipped = not is_flipped

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
