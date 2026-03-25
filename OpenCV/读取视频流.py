import cv2

# 打开默认摄像头（通常为设备索引 0）
# cap = cv2.VideoCapture(0)
# 也可以使用rtsp之类的视频流如下
# cap = cv2.VideoCapture("rtsp://username:password@192.168.1.1:554/stream")
# 也可以读取视频
# cap = cv2.VideoCapture("videos/1.mp4")
cap = cv2.VideoCapture("http://121.204.224.138:8081/rtp/20250908102038330000_20250908102038330000.live.flv?originTypeStr=rtp_push")

# 检查摄像头是否成功打开
if not cap.isOpened():
    print("无法打开摄像头")
    exit()

# 获取视频流信息
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
print(f"视频分辨率: {width} x {height}")
print(f"帧率: {fps}")
# 循环读取摄像头帧
while True:
    # 读取一帧
    ret, frame = cap.read()

    # 如果读取失败，则退出循环
    if not ret:
        print("无法接收帧，结束程序")
        break

    # 显示当前帧
    cv2.imshow('Camera Feed', frame)

    # 按 'q' 键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放摄像头资源并关闭窗口
cap.release()
cv2.destroyAllWindows()
