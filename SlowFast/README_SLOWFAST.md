# SlowFast 动作识别使用指南

## 📋 目录
- [什么是 SlowFast](#什么是-slowfast)
- [安装配置](#安装配置)
- [快速开始](#快速开始)
- [详细用法](#详细用法)
- [常见问题](#常见问题)

---

## 🎯 什么是 SlowFast

SlowFast 是 Facebook AI Research (FAIR) 在 CVPR 2019 提出的视频动作识别模型。

### 核心设计理念

**双路径架构**:
- **慢路径 (Slow Pathway)**
  - 低帧率采样 (如 8fps)
  - 高空间分辨率
  - 捕捉空间语义信息 (颜色、纹理、物体)
  - 通道数较多 (64 channels)

- **快路径 (Fast Pathway)**
  - 高帧率采样 (如 32fps)
  - 低时间分辨率
  - 捕捉快速运动的动态信息
  - 通道数较少 (8 channels)

### 工作原理

```
视频输入
    │
    ├──────────────┬──────────────┐
    │              │              │
┌───▼───┐      ┌───▼───┐      ┌───▼───┐
│帧采样  │      │帧采样  │      │帧采样  │
│(慢速)  │      │(快速)  │      │(快速)  │
└───┬───┘      └───┬───┘      └───┬───┘
    │              │              │
    ▼              ▼              ▼
┌────────┐    ┌────────┐    ┌────────┐
│3D CNN  │    │3D CNN  │    │3D CNN  │
│(慢)    │    │(快)    │    │(快)    │
└───┬────┘    └───┬────┘    └───┬────┘
    │             │              │
    │    ┌────────┴──────────────┘
    │    │  Lateral Connection
    │    │  (特征融合)
    ▼    ▼
┌──────────────┐
│   特征融合    │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│   分类器      │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  动作标签     │
└──────────────┘
```

### 应用场景

✅ **视频监控**: 异常行为检测、安全监控  
✅ **体育分析**: 动作标准度评估、战术分析  
✅ **人机交互**: 手势识别、姿态理解  
✅ **医疗健康**: 康复训练监测、老年看护  
✅ **娱乐**: 舞蹈教学、健身指导  

---

## 🔧 安装配置

### 方法 1: 官方 SlowFast (推荐用于研究)

```bash
# 1. 克隆仓库
git clone https://github.com/facebookresearch/SlowFast.git
cd SlowFast

# 2. 创建虚拟环境
conda create -n slowfast python=3.8
conda activate slowfast

# 3. 安装 PyTorch (根据你的 CUDA 版本)
# CUDA 11.1
conda install pytorch torchvision torchaudio cudatoolkit=11.1 -c pytorch -c nvidia

# 4. 安装依赖
pip install fvcore iopath yacs numpy tqdm opencv-python tensorboard protobuf

# 5. 安装 SlowFast
pip install -e .
```

### 方法 2: MMAction2 (更简单易用)

```bash
# 1. 安装 MMEngine 和 MMCV
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"

# 2. 安装 MMAction2
pip install mmpose
mim install "mmdet>=3.0.0"
mim install "mmaction2>=1.0.0rc1"
```

### 方法 3: 简化版本 (仅学习原理)

```bash
# 只需基础依赖
pip install torch torchvision opencv-python numpy matplotlib
```

---

## 🚀 快速开始

### 示例 1: 视频文件动作识别

```python
from slowfast_usage import SlowFastActionRecognizer

# 创建识别器
recognizer = SlowFastActionRecognizer(model_name="slowfast_r50")

# 加载模型
recognizer.load_model(checkpoint_path="path/to/checkpoint.pkl")

# 预测视频
results = recognizer.predict("video.mp4")

# 查看结果
print(f"Top-1 动作：{results['top_1_action']}")
print(f"置信度：{results['top_1_confidence']:.2%}")
```

### 示例 2: 摄像头实时识别

```python
# 从摄像头实时识别
recognizer.recognize_realtime(source=0)  # 0 表示默认摄像头
```

### 示例 3: 批量处理视频

```python
import os
from pathlib import Path

video_folder = Path("./videos")
for video_file in video_folder.glob("*.mp4"):
   print(f"\n处理：{video_file.name}")
    results = recognizer.predict(str(video_file))
    
    # 保存结果
    with open(f"./results/{video_file.stem}.txt", "w") as f:
        f.write(f"动作：{results['top_1_action']}\n")
        f.write(f"置信度：{results['top_1_confidence']:.2%}\n")
```

---

## 📖 详细用法

### 1. 自定义模型配置

```python
from slowfast.config.defaults import assert_and_infer_cfg
from slowfast.models import build_model

# 配置文件
cfg_file = "configs/Kinetics/SLOWFAST_8x8_R50.yaml"

# 加载配置
assert_and_infer_cfg()

# 构建模型
model = build_model(cfg)

# 加载权重
checkpoint = "SLOWFAST_8x8_R50.pkl"
model.load_state_dict(torch.load(checkpoint)["model_state"])
```

### 2. 视频预处理

```python
def custom_preprocess(video_path, num_frames=32, target_size=(224, 224)):
    """自定义视频预处理"""
    cap = cv2.VideoCapture(video_path)
    
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total-1, num_frames, dtype=int)
    
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            # BGR -> RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # 调整大小
            frame = cv2.resize(frame, target_size)
            # 归一化
            frame = frame.astype(np.float32) / 255.0
            frames.append(frame)
    
    cap.release()
    return np.array(frames)
```

### 3. 推理优化

```python
# GPU 推理
device = "cuda"
model.to(device)

with torch.no_grad():
    inputs = torch.from_numpy(frames).float().to(device)
    outputs = model(inputs)

# CPU 优化 (使用 OpenVINO)
# 或使用 TensorRT (NVIDIA GPU)
```

### 4. 结果可视化

```python
import matplotlib.pyplot as plt

def plot_results(results, top_k=5):
    """绘制 Top-K 结果"""
    actions = [item[0] for item in results['top_5'][:top_k]]
    confidences = [item[1] for item in results['top_5'][:top_k]]
    
    plt.figure(figsize=(10, 6))
    bars = plt.barh(actions, confidences)
    
    plt.xlabel('置信度')
    plt.title('Top-5 动作识别结果')
    plt.gca().invert_yaxis()
    
    # 添加数值标签
    for bar, conf in zip(bars, confidences):
        plt.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{conf:.2%}', va='center')
    
    plt.tight_layout()
    plt.savefig('results.png', dpi=300)
    plt.show()
```

---

## ❓ 常见问题

### Q1: SlowFast 和 I3D 有什么区别？

**A:** 
- **I3D**: 单一路径，同时处理时空信息
- **SlowFast**: 双路径分离处理，慢路径处理空间信息，快路径处理时间信息
- SlowFast 计算效率更高，精度更好

### Q2: 如何选择慢速和快速路径的帧率比？

**A:** 常用配置:
- **α=8**: 慢路径 8fps, 快路径 64fps (高精度)
- **α=4**: 慢路径 8fps, 快路径 32fps (平衡)
- **α=2**: 慢路径 8fps, 快路径 16fps (快速)

### Q3: 模型太大怎么办？

**A:** 优化方案:
1. 使用更小的 backbone (如 MobileNet)
2. 降低输入分辨率 (如 112x112)
3. 减少帧数 (如 16 帧)
4. 模型量化 (INT8)
5. 知识蒸馏

### Q4: 如何在自己的数据集上训练？

**A:** 步骤:
1. 准备数据集 (视频 + 标注)
2. 修改配置文件
3. 调整类别数
4. 迁移学习 (ImageNet 或 Kinetics 预训练)
5. 微调训练

### Q5: 实时性能如何优化？

**A:** 
- 使用轻量级模型 (MobileNetV3 backbone)
- 降低输入帧率和分辨率
- 跳帧处理 (每 N 帧检测一次)
- 多尺度推理
- TensorRT 加速

---

## 📚 参考资源

### 论文
- [SlowFast Networks for Video Recognition](https://arxiv.org/abs/1812.03982)
- [Quo Vadis, Action Recognition?](https://arxiv.org/abs/1705.07750)

### 代码仓库
- [官方 SlowFast](https://github.com/facebookresearch/SlowFast)
- [MMAction2](https://github.com/open-mmlab/mmaction2)
- [PaddleVideo](https://github.com/PaddlePaddle/PaddleVideo)

### 数据集
- [Kinetics-400/600/700](https://deepmind.com/research/open-source/kinetics)
- [AVA](https://research.google.com/ava/)
- [Something-Something](https://developer.qualcomm.com/software/ai-datasets/something-something)

### 在线 Demo
- [Hugging Face Spaces](https://huggingface.co/spaces)
- [Replicate](https://replicate.com/)

---

## 💡 实践建议

1. **入门**: 先用预训练模型测试，了解输出格式
2. **调参**: 从小数据集开始，调整超参数
3. **部署**: 考虑延迟和精度平衡
4. **监控**: 记录推理时间和准确率
5. **迭代**: 持续收集 bad cases 改进

---

**作者**: AI Assistant  
**更新时间**: 2026-03-11  
**适用版本**: SlowFast v1.0+
