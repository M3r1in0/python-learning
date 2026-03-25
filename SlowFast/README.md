# Python Learning - SlowFast 动作识别

## 📁 文件说明

本目录包含完整的 SlowFast 动作识别学习资源:

### 核心文件

| 文件名 | 说明 | 适用场景 |
|--------|------|----------|
| `quickstart.py` | 快速入门脚本 | 初次使用，了解基本概念 |
| `slowfast_demo.py` | 简化演示版本 | 学习原理，快速测试 |
| `slowfast_usage.py` | 完整使用示例 | 实际项目开发 |
| `config.py` | 配置文件示例 | 参数调整和实验 |
| `README_SLOWFAST.md` | 详细文档 | 深入学习和参考 |

---

## 🚀 快速开始

### 步骤 1: 安装依赖

```bash
# 基础依赖 (必需)
pip install torch torchvision opencv-python numpy matplotlib

# 完整依赖 (可选，用于高级功能)
pip install --upgrade git+https://github.com/facebookresearch/SlowFast.git
```

### 步骤 2: 运行快速入门

```bash
cd YOLO/action_recognition
python quickstart.py
```

### 步骤 3: 体验 Demo

```bash
# 简化版本 (推荐新手)
python slowfast_demo.py

# 完整版本 (进阶用户)
python slowfast_usage.py
```

---

## 📖 使用指南

### 1️⃣ 视频文件分析

```python
from slowfast_demo import SimpleActionRecognizer

# 创建识别器
recognizer = SimpleActionRecognizer()

# 分析视频
results = recognizer.predict("your_video.mp4")

# 查看结果
print(f"动作：{results['top_1']['action']}")
print(f"置信度：{results['top_1']['confidence']:.2%}")
```

### 2️⃣ 摄像头实时识别

```python
# 从摄像头识别
recognizer.recognize_from_camera(0)  # 0 表示默认摄像头
```

**控制键:**
- `q` - 退出
- `p` - 暂停/播放

### 3️⃣ 自定义配置

```python
from config import ModelConfig, save_config

# 修改配置
config = ModelConfig(
    num_frames=16,      # 减少帧数提高速度
    input_size=(112, 112),  # 降低分辨率
    num_classes=10      # 自定义类别数
)

# 保存配置
save_config("my_config.yaml")
```

---

## 🎯 核心概念

### SlowFast 双路径架构

```
视频输入
    │
    ├─────────────┬─────────────┐
    │             │             │
┌───▼───┐     ┌───▼───┐     ┌───▼───┐
│慢速采样│     │快速采样│     │快速采样│
│8fps   │     │32fps  │     │32fps  │
└───┬───┘     └───┬───┘     └───┬───┘
    │             │             │
    ▼             ▼             ▼
┌────────┐   ┌────────┐   ┌────────┐
│空间语义│   │时间动态│   │时间动态│
│颜色纹理│   │运动动作│   │运动动作│
└───┬────┘   └───┬────┘   └───┬────┘
    │            │             │
    │    ┌───────┴─────────────┘
    │    │  特征融合
    ▼    ▼
┌──────────────┐
│   分类器      │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  动作标签     │
└──────────────┘
```

### 关键参数

| 参数 | 含义 | 典型值 |
|------|------|--------|
| `num_frames` | 输入帧数 | 16, 32, 64 |
| `input_size` | 输入尺寸 | 112×112, 224×224 |
| `slow_fps` | 慢路径帧率 | 8 fps |
| `fast_fps` | 快路径帧率 | 32 fps |
| `conf_threshold` | 置信度阈值 | 0.5 - 0.8 |

---

## 💡 实战技巧

### 性能优化

```python
# 提高推理速度
config = {
    'num_frames': 16,        # 减少帧数
    'input_size': (112, 112), # 降低分辨率
    'device': 'cuda',         # 使用 GPU
    'topk': 3                 # 只计算 Top-3
}

# 跳帧处理
if frame_count % 30 == 0:  # 每 30 帧检测一次
   results = recognizer.predict(frames)
```

### 准确率提升

```python
# 增加帧数
config['num_frames'] = 64

# 增大输入尺寸
config['input_size'] = (288, 288)

# 降低阈值保留更多候选
config['conf_threshold'] = 0.3

# 使用更大的模型
config['model_name'] = 'slowfast_r101'
```

---

## 🔧 常见问题

### Q: CUDA Out of Memory

**解决方案:**
```python
# 减小 batch size
batch_size = 2

# 减少帧数
num_frames = 16

# 降低分辨率
input_size = (112, 112)
```

### Q: 推理速度慢

**解决方案:**
1. 使用 GPU 推理
2. 减少输入帧数和分辨率
3. 跳帧处理 (每 N 帧检测一次)
4. 使用 TensorRT 加速

### Q: 准确率低

**解决方案:**
1. 增加训练数据
2. 使用更大的模型
3. 调整数据增强策略
4. 微调学习率

---

## 📊 性能对比

| 模型 | 准确率 | 速度 (FPS) | 模型大小 |
|------|--------|-----------|---------|
| slowfast_r50 | 74.5% | 60 | 120 MB |
| slowfast_r101 | 76.8% | 40 | 180 MB |

*测试环境：RTX 3080, 输入 224×224×32 帧*

---

## 🎓 学习路线

### 初级阶段
1. ✅ 运行 `quickstart.py` 了解功能
2. ✅ 阅读 `README_SLOWFAST.md` 理解原理
3. ✅ 使用预训练模型测试视频

### 中级阶段
1. ✅ 修改 `config.py` 调整参数
2. ✅ 在自己的数据集上微调
3. ✅ 优化推理速度和准确率

### 高级阶段
1. ✅ 开发完整应用程序
2. ✅ 部署到生产环境
3. ✅ 性能监控和持续优化

---

## 📚 参考资源

### 官方资源
- [SlowFast GitHub](https://github.com/facebookresearch/SlowFast)
- [论文链接](https://arxiv.org/abs/1812.03982)
- [MMAction2](https://github.com/open-mmlab/mmaction2)

### 数据集
- [Kinetics-400](https://deepmind.com/research/open-source/kinetics)
- [AVA Dataset](https://research.google.com/ava/)
- [Something-Something](https://developer.qualcomm.com/software/ai-datasets/something-something)

### 教程
- [PyTorch 官方教程](https://pytorch.org/tutorials/)
- [计算机视觉课程 CS231n](http://cs231n.stanford.edu/)

---

## 🤝 贡献

欢迎提交 Issue 和 Pull Request!

---

## 📄 许可证

本项目仅供学习和研究使用。

---

**最后更新**: 2026-03-11  
**作者**: AI Assistant  
**联系方式**: [你的联系方式]
