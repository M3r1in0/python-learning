"""
只录制有检测到目标的片段（节省空间）
"""
from ultralytics import YOLO
import cv2
from datetime import datetime

model = YOLO("../models/yolo11n.pt")
cap = cv2.VideoCapture("./videos/1.mp4")

frame_width = int(cap.get(3))
frame_height = int(cap.get(4))
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
fourcc = cv2.VideoWriter_fourcc(*'mp4v')

out = None
is_recording = False
recording_start_time = None

# 配置参数
CONF_THRESHOLD = 0.5  # 置信度阈值
RECORD_DURATION = 10  # 检测到目标后录制秒数
FRAME_COUNT = 0

print("开始监控...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    FRAME_COUNT += 1
    results = model(frame, verbose=False)

    # 检查是否有检测到目标
    has_detection = False
    for result in results:
        if result.boxes is not None:
            for box in result.boxes:
                conf = float(box.conf[0])
                if conf > CONF_THRESHOLD:
                    has_detection = True
                    break

    # 检测到目标，开始/继续录制
    if has_detection:
        if not is_recording:
            # 创建新的录像文件
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"alert_{timestamp}.mp4"
            out = cv2.VideoWriter(filename, fourcc, fps, (frame_width, frame_height))
            is_recording = True
            recording_start_time = FRAME_COUNT
            print(f"检测到目标！开始录制：{filename}")

        # 绘制并保存
        annotated_frame = results[0].plot()
        out.write(annotated_frame)

    # 正在录制但没有检测到目标
    elif is_recording:
        # 继续录制指定时长
        if FRAME_COUNT - recording_start_time < RECORD_DURATION * fps:
            annotated_frame = results[0].plot()
            out.write(annotated_frame)
        else:
            # 停止录制
            out.release()
            is_recording = False
            out = None
            print("录制结束")

    # 实时显示
    annotated_frame = results[0].plot()
    cv2.imshow('Monitoring', annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        if is_recording:
            out.release()
        break

cap.release()
cv2.destroyAllWindows()

