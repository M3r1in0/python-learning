from ultralytics import YOLO
import cv2

model = YOLO("../models/yolo11n.pt")
cap = cv2.VideoCapture("../videos/1.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO 检测 + 绘制
    results = model(frame, verbose=False)
    annotated_frame = results[0].plot()

    # 实时显示窗口
    cv2.imshow('Detection Preview', annotated_frame)  # ← 这就是实时预览

    # 按 q 键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
