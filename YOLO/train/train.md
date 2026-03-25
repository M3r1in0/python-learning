1. 准备数据集
数据集需要按照以下结构组织：
datasets/
├── images/
│   ├── train/    # 训练图片
│   └── val/      # 验证图片
└── labels/
    ├── train/    # 训练标签（.txt 文件）
    └── val/      # 验证标签（.txt 文件）
每个标签文件的格式（每行一个目标）：
class_id x_center y_center width height
（坐标已归一化到 0-1 之间）

2. 创建配置文件
创建 data.yaml 文件：
# 数据集路径
path: ./datasets  # 数据集根目录
train: images/train  # 训练集相对路径
val: images/val    # 验证集相对路径

# 类别信息
nc: 80  # 类别数量
names: ['person', 'bicycle', 'car', ...]  # 类别名称列表

3. 开始训练
from ultralytics import YOLO

# 加载预训练模型
model = YOLO("yolo11n.pt")  # 可以选择 n/s/m/l/x 不同大小

# 开始训练
results = model.train(
    data="data.yaml",        # 数据集配置文件路径
    epochs=100,              # 训练轮数
    imgsz=640,               # 输入图像尺寸
    batch=16,                # 批次大小
    device=0,                # GPU 设备 (0 或 'cpu')
    workers=8,               # 数据加载线程数
    optimizer='Adam',        # 优化器
    patience=50,             # 早停耐心值
    save=True,               # 保存检查点
    project='runs/detect',   # 项目目录
    name='train',           # 实验名称
)

4. 命令行训练方式
# 基本训练
yolo detect train data=data.yaml model=yolo11n.pt epochs=100 imgsz=640

# 使用更多参数
yolo detect train data=data.yaml model=yolo11n.pt epochs=100 imgsz=640 batch=16 device=0 optimizer=Adam


5. 训练结果查看
训练完成后，结果保存在 runs/detect/train/ 目录：
runs/detect/train/
├── weights/
│   ├── best.pt      # 最佳模型权重
│   └── last.pt      # 最后一轮权重
├── results.csv      # 训练指标 CSV
├── confusion_matrix.png  # 混淆矩阵
├── F1_curve.png     # F1 分数曲线
├── precision_curve.png
├── recall_curve.png
└── PR_curve.png     # 精确率 - 召回率曲线

6. 使用训练好的模型
# 加载训练好的模型
model = YOLO("runs/detect/train/weights/best.pt")

# 进行预测
results = model("./images/test.jpg")

# 或者用命令行
yolo predict model=runs/detect/train/weights/best.pt source=./images/test.jpg

## 关键参数说明

| 参数 | 说明 | 常用值 |
|------|------|--------|
| `epochs` | 训练轮数 | 100-300 |
| `imgsz` | 图像尺寸 | 640 |
| `batch` | 批次大小 | 16/32/64 |
| `device` | 设备 | 0(GPU) 或 'cpu' |
| `workers` | 数据加载线程 | 8 |
| `patience` | 早停耐心值 | 30-50 |
| `lr0` | 初始学习率 | 0.01 |

