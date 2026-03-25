from ultralytics import YOLO
import cv2
model = YOLO("../models/yolo11n.pt")
results = model("./images/apple.png")

# 方式 1：直接获取绘制好的图像
for result in results:
    # plot() 返回绘制了检测框的 numpy 数组 (BGR 格式)
    annotated_frame = result.plot()

    # 保存结果
    cv2.imwrite("result.jpg", annotated_frame)

    # 或者显示结果
    # cv2.imshow("Detection", annotated_frame)
    # cv2.waitKey(0)

# 方式 2：自动保存（推荐）
results = model("./images/apple.png", save=True)
# 自动保存到 runs/detect/predict/ 目录
