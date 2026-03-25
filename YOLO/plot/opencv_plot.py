import cv2
from ultralytics import YOLO

model = YOLO("../models/yolo11n.pt")
results = model("./images/apple.png")

for result in results:
    if result.boxes is not None:
        # 获取原始图像
        img = result.orig_img

        # 遍历所有检测框
        for box in result.boxes:
            # 获取坐标
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # 获取类别和置信度
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = f"{result.names[cls_id]} {conf:.2f}"

            # 绘制矩形框
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # 绘制标签背景
            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (x1, y1 - text_h - baseline), (x1 + text_w, y1), (0, 255, 0), -1)

            # 绘制文字
            cv2.putText(img, label, (x1, y1 - baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # 保存结果
        cv2.imwrite("result_cv2.jpg", img)
