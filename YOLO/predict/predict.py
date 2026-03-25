import time

from ultralytics import YOLO
start_time = time.time()
model = YOLO("../models/yolo11n.pt")  # 加载模型
load_model_time = time.time()
results = model("../images/apple.png",save=True)  # 检测图片，默认不保存
end_time = time.time()
print(f"加载模型耗时：{load_model_time - start_time:.2f}s")
print(f"模型推理耗时：{end_time - load_model_time:.2f}s")
# print(results)
"""
每个 Result 对象包含以下核心组件：
    boxes - 边界框对象（目标检测的核心数据）存在且有数据 → 表示检测到目标
    xyxy: 边界框坐标（左上角和右下角坐标）
    conf: 检测置信度
    cls: 类别 ID
    masks - 分割掩码（实例分割任务使用）
    keypoints - 关键点数据（姿态估计任务使用）
    probs - 分类概率（图像分类任务使用）
    names - 类别名称映射字典（如 {0: 'person', 1: 'dog', ...}），也就是模型所有的标签
    orig_img - 原始输入图像的 numpy 数组
    orig_shape - 原始图像的尺寸 (高，宽)
    path - 原始图像的路径
    speed - 各阶段耗时（预处理、推理、后处理的时间）
    save_dir - 结果保存路径
"""
# 查看模型具体返回结果 ——> results[0] - 第一个（也是唯一一个）Results 对象，包含这张图片的所有检测结果
for result in results:
    # 检查是否有检测结果
    if result.boxes is not None:
        # 查看所有 boxes 的原始数据
        print(result.boxes.xyxy)  # 所有坐标
        print(result.boxes.conf)  # 所有置信度
        print(result.boxes.cls)  # 所有类别 ID
        print(result.names)  # 所有类别名称映射
        # 遍历所有检测到的目标
        for i, box in enumerate(result.boxes):
            # === 置信度 ===
            confidence = float(box.conf[0])  # 或者 box.conf.item()

            # === 类别 ID 和标签 ===
            class_id = int(box.cls[0])  # 类别 ID（数字）
            class_name = result.names[class_id]  # 类别名称（字符串标签）

            # === 边界框坐标 ===
            x1, y1, x2, y2 = box.xyxy[0]  # 左上角和右下角坐标

            print(f"目标 {i + 1}:")
            print(f"  标签：{class_name}")
            print(f"  类别 ID: {class_id}")
            print(f"  置信度：{confidence:.4f}")
            print(f"  位置：({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")
    else:
        print("未检测到任何目标")
    # boxes = result.boxes
    # if boxes is not None:
    #     print(f"检测到 {len(boxes)} 个目标")
    #     for i, box in enumerate(boxes):
    #         print(f"目标 {i}: 类别={result.names[int(box.cls)]}, 置信度={box.conf}")
