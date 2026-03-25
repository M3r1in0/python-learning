"""
 使用 OpenCV 实时绘制并录制（推荐）
"""
from ultralytics import YOLO
import cv2

model = YOLO("../models/yolo11n.pt")

# 打开摄像头或视频流
cap = cv2.VideoCapture("../videos/1.mp4")  # 或 rtsp://...

# 视频保存参数
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30

# 创建 VideoWriter 对象
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 或 'XVID', 'H264'
out = cv2.VideoWriter('detection_output.mp4', fourcc, fps, (frame_width, frame_height))

print("开始录制...按 q 退出")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 进行检测
    results = model(frame, verbose=False)

    # 绘制检测框
    for result in results:
        annotated_frame = result.plot()  # 返回带标记的帧

        # 保存带标记的帧
        out.write(annotated_frame)

        # 实时显示（可选）
        cv2.imshow('Detection', annotated_frame)

    # 按 q 退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
cap.release()
out.release()
cv2.destroyAllWindows()
print("视频已保存到 detection_output.mp4")


