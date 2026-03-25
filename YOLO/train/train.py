from ultralytics import YOLO

if __name__ == "__main__":
    # 1. 加载模型
    model = YOLO("yolo11n.pt")

    # 2. 训练模型
    results = model.train(
        data="data.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,  # 使用 GPU 0
        patience=30,
        augment=True,  # 数据增强
        lr0=0.01,  # 初始学习率
    )

    # 3. 验证模型
    metrics = model.val()

    # 4. 使用新模型预测
    results = model("path/to/image.jpg")
