"""
SlowFast 动作识别实战示例
=========================

这个脚本演示如何使用 SlowFast 进行视频动作识别。

安装依赖:
    # 方法 1: 使用官方 SlowFast (需要较多配置)
    pip install --upgrade git+https://github.com/facebookresearch/SlowFast.git

    # 方法 2: 使用 MMAction2 (更简单易用)
    pip install mmaction2

    # 基础依赖
    pip install torch torchvision opencv-python numpy pandas tqdm
"""

import cv2
import numpy as np
import torch
from typing import List, Tuple, Dict
import time


class SimpleActionRecognizer:
    """简化的动作识别器 - 模拟 SlowFast 的工作原理"""

    def __init__(self):
        """初始化识别器"""
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"使用设备：{self.device}")

        # Kinetics-400 常见动作类别
        self.action_classes = [
            "walking", "running", "jumping", "sitting", "standing",
            "eating", "drinking", "reading", "writing", "typing",
            "talking", "laughing", "crying", "sleeping", "cooking",
            "cleaning", "driving", "cycling", "swimming", "dancing",
            "singing", "playing guitar", "piano", "sports", "exercising",
            "hugging", "kissing", "fighting", "arguing", "shopping",
            "working on computer", "watching TV", "listening to music",
            "taking photo", "video call", "presentation", "meeting"
        ]

        # 模型参数
        self.num_frames = 32
        self.frame_size = (224, 224)
        self.fps = 30

    def extract_frames(self, video_path: str, num_frames: int = None) -> List[np.ndarray]:
        """
        从视频中提取帧

        Args:
            video_path: 视频文件路径
            num_frames: 要提取的帧数

        Returns:
            frames: 帧列表
        """
        if num_frames is None:
            num_frames = self.num_frames

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"无法打开视频：{video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))

        print(f"\n视频信息:")
        print(f"  FPS: {fps}")
        print(f"  总帧数：{total_frames}")
        print(f"  时长：{total_frames / fps:.2f}秒")

        # 均匀采样
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret:
                # BGR -> RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, self.frame_size)
                frames.append(frame)
            else:
                # 失败则创建黑帧
                frames.append(np.zeros((self.frame_size[1], self.frame_size[0], 3), dtype=np.uint8))

        cap.release()
        return frames

    def preprocess_frames(self, frames: List[np.ndarray]) -> torch.Tensor:
        """
        预处理帧数据

        Args:
            frames: 帧列表

        Returns:
            tensor: 预处理后的张量 (B, C, T, H, W)
        """
        # 转换为 numpy 数组
        frames_array = np.array(frames)  # (T, H, W, C)

        # 归一化到 [0, 1]
        frames_normalized = frames_array.astype(np.float32) / 255.0

        # 转换为 (C, T, H, W)
        frames_transposed = np.transpose(frames_normalized, (3, 0, 1, 2))

        # 添加 batch 维度 -> (1, C, T, H, W)
        frames_batch = np.expand_dims(frames_transposed, axis=0)

        # 转换为 torch tensor
        tensor = torch.from_numpy(frames_batch).float()

        return tensor

    def predict(self, video_input) -> Dict:
        """
        预测动作

        Args:
            video_input: 视频路径或帧列表

        Returns:
            results: 预测结果
        """
        print("\n" + "="*60)
        print("开始动作识别...")
        print("="*60)

        # 如果是路径，先提取帧
        if isinstance(video_input, str):
            frames = self.extract_frames(video_input)
        else:
            frames = video_input

        print(f"\n输入帧形状：{len(frames)}帧，每帧{self.frame_size}")

        # 预处理
        print("正在预处理...")
        input_tensor = self.preprocess_frames(frames)
        print(f"输入张量形状：{input_tensor.shape}")

        # 模拟推理过程
        print("正在进行模型推理...")
        time.sleep(1)  # 模拟推理时间

        # 模拟输出（实际应该调用模型）
        # 这里使用随机值模拟
        num_classes = len(self.action_classes)
        logits = torch.randn(1, num_classes)
        probabilities = torch.softmax(logits, dim=1)[0]

        # 获取 Top-5
        topk_values, topk_indices = torch.topk(probabilities, k=min(5, num_classes))

        results = {
            'top_1': {
                'action': self.action_classes[topk_indices[0].item()],
                'confidence': topk_values[0].item()
            },
            'top_5': [
                (self.action_classes[idx.item()], prob.item())
                for idx, prob in zip(topk_indices, topk_values)
            ],
            'all_probabilities': probabilities.numpy()
        }

        # 打印结果
        print("\n" + "="*60)
        print("预测结果")
        print("="*60)
        print(f"Top-1: {results['top_1']['action']} ({results['top_1']['confidence']:.2%})")
        print("\nTop-5 动作:")
        for i, (action, conf) in enumerate(results['top_5'], 1):
            print(f"  {i}. {action}: {conf:.2%}")

        return results

    def recognize_from_camera(self, camera_id: int = 0):
        """
        从摄像头实时识别动作

        Args:
            camera_id: 摄像头 ID
        """
        print("\n启动摄像头实时识别...")
        print("按 'q' 退出，按 'p' 暂停/播放")

        cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            raise ValueError(f"无法打开摄像头 {camera_id}")

        frame_buffer = []
        paused = False
        current_prediction = None
        predict_interval = 30  # 每 30 帧预测一次
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            if not paused:
                # 预处理帧
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_resized = cv2.resize(frame_rgb, self.frame_size)
                frame_buffer.append(frame_resized)

                # 保持缓冲区大小
                if len(frame_buffer) > self.num_frames:
                    frame_buffer.pop(0)

                # 定期预测
                if len(frame_buffer) >= self.num_frames and frame_count % predict_interval == 0:
                    print(f"\n帧 {frame_count}: 正在预测...")

                    # 简化预测：基于帧差异的简单启发式方法
                    # 实际应该调用深度学习模型
                    motion_level = self._estimate_motion(frame_buffer)

                    # 根据运动水平给出简单预测
                    if motion_level > 15:
                        predicted_action = "running"
                        confidence = min(0.9, motion_level / 20)
                    elif motion_level > 8:
                        predicted_action = "walking"
                        confidence = min(0.85, motion_level / 15)
                    elif motion_level > 3:
                        predicted_action = "standing"
                        confidence = 0.7
                    else:
                        predicted_action = "sitting"
                        confidence = 0.6

                    current_prediction = {
                        'action': predicted_action,
                        'confidence': confidence,
                        'motion_level': motion_level
                    }

                # 显示预测结果
                if current_prediction:
                    action = current_prediction['action']
                    conf = current_prediction['confidence']

                    # 主标签
                    label = f"{action}: {conf:.2%}"
                    cv2.putText(frame, label, (10, 30),
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                    # 运动水平
                    motion_text = f"Motion: {current_prediction.get('motion_level', 0):.1f}"
                    cv2.putText(frame, motion_text, (10, 60),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)

            # 显示状态
            status = "PAUSED" if paused else "LIVE"
            cv2.putText(frame, status, (frame.shape[1] - 100, 30),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # 显示帧
            cv2.imshow('Action Recognition', frame)

            # 键盘控制
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                print(f"{'已暂停' if paused else '已继续'}")

        cap.release()
        cv2.destroyAllWindows()

    def _estimate_motion(self, frames: List[np.ndarray]) -> float:
        """
        估计视频中的运动水平（简化版本）

        Args:
            frames: 帧列表

        Returns:
            motion_score: 运动分数
        """
        if len(frames) < 2:
            return 0.0

        # 计算连续帧之间的差异
        total_diff = 0
        count = 0

        for i in range(1, len(frames)):
            prev_gray = cv2.cvtColor(frames[i-1], cv2.COLOR_RGB2GRAY)
            curr_gray = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)

            # 计算帧差
            diff = cv2.absdiff(prev_gray, curr_gray)
            mean_diff = np.mean(diff)

            total_diff += mean_diff
            count += 1

        avg_motion = total_diff / count if count > 0 else 0
        return avg_motion


def demo_video_file():
    """演示：分析视频文件"""
    print("\n" + "="*60)
    print("示例 1: 视频文件动作识别")
    print("="*60)

    recognizer = SimpleActionRecognizer()

    # 让用户输入视频路径
    video_path = input("\n请输入视频文件路径 (直接回车使用示例): ").strip()

    if not video_path:
        print("使用示例模式（无实际视频）")
        # 创建模拟帧
        frames = [np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                 for _ in range(32)]
        recognizer.predict(frames)
    else:
        try:
            results = recognizer.predict(video_path)
        except Exception as e:
            print(f"错误：{e}")


def demo_camera():
    """演示：摄像头实时识别"""
    print("\n" + "="*60)
    print("示例 2: 摄像头实时动作识别")
    print("="*60)

    recognizer = SimpleActionRecognizer()

    camera_id = input("\n请输入摄像头 ID (默认 0): ").strip()
    camera_id = int(camera_id) if camera_id.isdigit() else 0

    try:
        recognizer.recognize_from_camera(camera_id)
    except Exception as e:
        print(f"错误：{e}")


def explain_slowfast():
    """解释 SlowFast 原理"""
    print("\n" + "="*60)
    print("SlowFast模型详解")
    print("="*60)

    explanation = """
SlowFast网络架构:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

双路径设计:
┌─────────────────┐     ┌─────────────────┐
│   Slow Pathway  │     │   Fast Pathway  │
│   (慢速路径)      │     │   (快速路径)      │
├─────────────────┤     ├─────────────────┤
│ 低帧率 (8fps)    │     │ 高帧率 (32fps)   │
│ 高分辨率         │     │ 低分辨率         │
│ 捕捉空间语义     │     │ 捕捉时间动态     │
│ (颜色、纹理等)   │     │ (运动、动作等)   │
│ 通道数多 (64)    │     │ 通道数少 (8)      │
└────────┬────────┘     └────────┬────────┘
         │                       │
         │    Lateral Connection │
         │    (侧向连接)          │
         └───────────┬───────────┘
                     │
              ┌──────▼──────┐
              │  Fusion     │
              │  (特征融合)  │
              └──────┬──────┘
                     │
              ┌──────▼──────┐
              │  Classifier │
              │  (分类器)    │
              └──────┬──────┘
                     │
              ┌──────▼──────┐
              │  Action     │
              │  Label      │
              └─────────────┘

核心特点:
1. 仿生学原理：模仿灵长类视觉系统
   - 慢路径类似 P 细胞 (Parvocellular): 处理颜色和细节
   - 快路径类似 M 细胞 (Magnocellular): 处理运动

2. 高效性：
   - 快路径通道数少，计算量小
   - 大部分计算在慢路径
   - 总体 FLOPs 降低 2-3 倍

3. 性能优异:
   - Kinetics-400: 达到 state-of-the-art
   - AVA 动作检测：排名第一

应用场景:
✓ 视频监控与分析
✓ 体育赛事分析
✓ 人机交互
✓ 异常行为检测
✓ 健身指导
✓ 舞蹈教学

常用数据集:
• Kinetics-400/600/700 (400/600/700 类动作)
• AVA (原子视觉动作)
• Something-Something (物体交互动作)
• Charades (日常活动)

    """
    print(explanation)


def main():
    """主函数"""
    print("\n" + "═"*60)
    print("SlowFast 动作识别系统")
    print("═"*60)

    while True:
        print("\n请选择功能:")
        print("1. 视频文件动作识别")
        print("2. 摄像头实时识别")
        print("3. 了解 SlowFast 原理")
        print("4. 退出")

        choice = input("\n请输入选项 (1-4): ").strip()

        if choice == "1":
            demo_video_file()
        elif choice == "2":
            demo_camera()
        elif choice == "3":
            explain_slowfast()
        elif choice == "4":
            print("\n再见！")
            break
        else:
            print("无效选项，请重新输入")


if __name__ == "__main__":
    main()