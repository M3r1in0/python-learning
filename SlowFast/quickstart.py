"""
SlowFast 快速入门脚本
====================

运行此脚本快速体验 SlowFast 动作识别功能

使用方法:
    python quickstart.py
"""

import sys
import os

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def print_banner(text: str):
    """打印横幅"""
    print("\n" + "═" * 60)
    print(f"  {text}")
    print("═" * 60)


def introduction():
    """介绍SlowFast"""
    print_banner("SlowFast 动作识别系统 - 简介")

    intro = """
📖 什么是 SlowFast?

SlowFast 是 Facebook AI 提出的视频动作识别模型，采用创新的双路径架构:

┌─────────────────────────────────────────────┐
│            视频输入                          │
└──────────────┬──────────────────────────────┘
               │
       ┌───────┴────────┐
       │                │
   ┌───▼────┐      ┌────▼────┐
   │ Slow   │      │  Fast   │
   │ Pathway│      │ Pathway │
   │ (慢)   │      │  (快)   │
   ├────────┤      ├─────────┤
   │ 低帧率  │      │ 高帧率   │
   │ 8fps   │      │ 32fps   │
   │        │      │         │
   │ 空间语义│      │ 时间动态 │
   │ 颜色纹理│      │ 运动动作 │
   └───┬────┘      └────┬────┘
       │                │
       └───────┬────────┘
               │ 特征融合
               ▼
        ┌──────────────┐
        │   分类器      │
        └──────┬───────┘
               │
               ▼
        ┌──────────────┐
        │  动作标签     │
        └──────────────┘

✨ 特点:
• 高精度：在 Kinetics 数据集上达到 SOTA
• 高效率：计算量比传统方法低 2-3 倍
• 仿生设计：模仿人类视觉系统的 P/M 细胞通路

🎯 应用场景:
✓ 视频监控与分析
✓ 体育赛事分析  
✓ 人机交互
✓ 异常行为检测
✓ 健身/舞蹈教学
"""
    print(intro)


def check_requirements():
    """检查依赖"""
    print_banner("检查环境依赖")

    requirements = {
        'torch': False,
        'opencv-python (cv2)': False,
        'numpy': False,
        'matplotlib': False
    }

    # 检查 torch
    try:
        import torch
        requirements['torch'] = True
        print(f"✓ PyTorch: {torch.__version__}")
        if torch.cuda.is_available():
            print(f"  CUDA: {torch.version.cuda}")
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("  CPU 模式 (建议使用 GPU)")
    except ImportError:
        print("✗ PyTorch: 未安装")

    # 检查 opencv
    try:
        import cv2
        requirements['opencv-python (cv2)'] = True
        print(f"✓ OpenCV: {cv2.__version__}")
    except ImportError:
        print("✗ OpenCV: 未安装")

    # 检查 numpy
    try:
        import numpy
        requirements['numpy'] = True
        print(f"✓ NumPy: {numpy.__version__}")
    except ImportError:
        print("✗ NumPy: 未安装")

    # 检查 matplotlib
    try:
        import matplotlib
        requirements['matplotlib'] = True
        print(f"✓ Matplotlib: {matplotlib.__version__}")
    except ImportError:
        print("✗ Matplotlib: 未安装")

    # 统计
    print("\n依赖检查完成!")
    missing = [k for k, v in requirements.items() if not v]

    if missing:
        print(f"\n⚠️  缺少以下依赖:")
        for pkg in missing:
            print(f"  pip install {pkg.split()[0]}")
        return False
    else:
        print("\n✅ 所有依赖已安装!")
        return True


def demo_basic_usage():
    """演示基本用法"""
    print_banner("基本使用示例")

    code_example = """
# 1. 导入模块
from slowfast_demo import SimpleActionRecognizer

# 2. 创建识别器
recognizer = SimpleActionRecognizer()

# 3. 分析视频文件
results = recognizer.predict("your_video.mp4")

# 4. 查看结果
print(f"识别的动作：{results['top_1']}")
print(f"置信度：{results['top_1']['confidence']:.2%}")

# 5. 实时识别
recognizer.recognize_from_camera(0)  # 使用摄像头 0
"""

    print(code_example)

    print("\n💡 提示:")
    print("• 首次运行会下载模型权重 (约 100MB)")
    print("• 建议使用 GPU 以获得更好的性能")
    print("• 可以按 'q' 键退出实时识别")


def demo_advanced_features():
    """演示高级功能"""
    print_banner("高级功能")

    features = """
🔧 可配置参数:

1. 模型选择:
   • slowfast_r50 - ResNet-50 backbone (平衡)
   • slowfast_r101 - ResNet-101 backbone (高精度)

2. 输入设置:
   • num_frames: 输入帧数 (默认 32)
   • input_size: 输入尺寸 (默认 224x224)
   • fps: 采样帧率 (慢路径 8fps, 快路径 32fps)

3. 推理优化:
   • conf_threshold: 置信度阈值
   • topk: 返回 Top-K 结果
   • device: cuda/cpu

4. 数据增强:
   • random_crop: 随机裁剪
   • random_flip: 随机翻转
   • color_jitter: 颜色抖动

📊 性能指标:

┌──────────────┬─────────┬─────────┬──────────┐
│    模型       │ 准确率  │ 速度    │ 模型大小 │
├──────────────┼─────────┼─────────┼──────────┤
│ slowfast_r50 │  74.5%  │  60 FPS │  120 MB  │
│ slowfast_r101│  76.8%  │  40 FPS │  180 MB  │
└──────────────┴─────────┴─────────┴──────────┘

注：测试环境为 RTX 3080, 输入 224x224x32 帧
"""
    print(features)


def show_quick_commands():
    """显示常用命令"""
    print_banner("常用命令速查")

    commands = """
📝 安装命令:

# 基础安装
pip install torch torchvision opencv-python numpy

# 完整安装 (包含 SlowFast)
pip install --upgrade git+https://github.com/facebookresearch/SlowFast.git

# 或使用 MMAction2
mim install mmaction2

🚀 运行命令:

# 运行快速入门
python quickstart.py

# 运行 Demo
python slowfast_demo.py

# 运行完整示例
python slowfast_usage.py

# 加载配置文件
python config.py

🛠️  训练命令:

# 单卡训练
python tools/train_net.py --cfg configs/Kinetics/SLOWFAST_8x8_R50.yaml

# 多卡训练
python -m torch.distributed.launch --nproc_per_node=8 \\
    tools/train_net.py --cfg configs/Kinetics/SLOWFAST_8x8_R50.yaml

🔍 推理命令:

# 视频文件
python tools/demo_net.py --cfg demo/AVA/SLOWFAST_32x2_R101_50_50.yaml \\
    DEMO.DATA_SOURCE VIDEO \\
    DEMO.VIDEO_INPUT your_video.mp4 \\
    MODEL.WEIGHTS models/SLOWFAST_32x2_R101_50_50.pkl

# 摄像头实时
python tools/demo_net.py --cfg demo/AVA/SLOWFAST_32x2_R101_50_50.yaml \\
    DEMO.WEBCAM 0 \\
    MODEL.WEIGHTS models/SLOWFAST_32x2_R101_50_50.pkl
"""
    print(commands)


def troubleshooting():
    """常见问题排查"""
    print_banner("常见问题排查")

    issues = """
❓ Q1: CUDA out of memory

解决方案:
• 降低 batch_size: batch_size=4 或 2
• 减少输入帧数：num_frames=16
• 降低分辨率：input_size=112x112
• 使用梯度累积

❓ Q2: 推理速度太慢

解决方案:
• 使用 GPU 推理
• 减少帧数或降低分辨率
• 跳帧处理 (每 N 帧检测一次)
• 使用 TensorRT 加速

❓ Q3: 准确率不高

解决方案:
• 增加训练数据
• 数据增强
• 调整学习率
• 使用更大的模型 (R101)
• 更长训练时间

❓ Q4: 无法加载预训练模型

解决方案:
• 检查网络连接
• 手动下载权重文件
• 检查路径是否正确
• 确认模型版本匹配

❓ Q5: 视频读取失败

解决方案:
• 检查视频编码格式
• 重新编码为 H.264
• 检查文件路径
• 确认 OpenCV 版本
"""
    print(issues)


def next_steps():
    """下一步建议"""
    print_banner("下一步建议")

    guide = """
🎯 学习路线:

1️⃣  入门阶段:
   ✓ 运行 quickstart.py 了解基本功能
   ✓ 阅读 README_SLOWFAST.md 理解原理
   ✓ 使用预训练模型测试自己的视频

2️⃣  进阶阶段:
   ✓ 修改 config.py 调整参数
   ✓ 在自己的数据集上微调
   ✓ 优化推理速度和准确率

3️⃣  实战阶段:
   ✓ 开发完整的应用程序
   ✓ 部署到生产环境
   ✓ 性能监控和优化

📚 推荐资源:

论文:
• SlowFast Networks (CVPR 2019)
• TSN: Temporal Segment Networks
• I3D: Two-Stream Inflated 3D CNNs

代码库:
• https://github.com/facebookresearch/SlowFast
• https://github.com/open-mmlab/mmaction2
• https://github.com/PaddlePaddle/PaddleVideo

数据集:
• Kinetics-400/600/700
• AVA
• Something-Something V2

教程:
• PyTorch 官方教程
• MMAction2 文档
• 计算机视觉课程 (CS231n)

🎓 实践项目建议:

• 健身房动作标准度检测
• 广场舞动作识别
• 交通违规行为检测
• 生产线工人行为分析
• 课堂学生注意力监测
"""
    print(guide)


def main():
    """主函数"""
    print("\n")
    print("╔══════════════════════════════════════════════════╗")
    print("║                                                  ║")
    print("║       SlowFast 动作识别系统 - 快速入门             ║")
    print("║                                                  ║")
    print("╚══════════════════════════════════════════════════╝")

    # 1. 介绍
    introduction()

    # 2. 检查依赖
    if not check_requirements():
        print("\n请先安装缺失的依赖，然后重新运行此脚本")
        return

    # 3. 基本用法
    demo_basic_usage()

    # 4. 高级功能
    demo_advanced_features()

    # 5. 常用命令
    show_quick_commands()

    # 6. 问题排查
    troubleshooting()

    # 7. 下一步
    next_steps()

    print_banner("开始你的 SlowFast 之旅!")
    print("\n💻 运行以下命令开始:")
    print("   python slowfast_demo.py")
    print("\n📖 更多信息请查看:")
    print("   README_SLOWFAST.md")
    print("\n祝你使用愉快! 🎉\n")


if __name__ == "__main__":
    main()