from ultralytics import YOLO
import cv2
from datetime import datetime
import os


class SecurityRecorder:
    def __init__(self, source=0):
        self.model = YOLO("yolo11n.pt")
        self.cap = cv2.VideoCapture(source)

        self.frame_width = int(self.cap.get(3))
        self.frame_height = int(self.cap.get(4))
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 30
        self.fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        # 配置
        self.conf_threshold = 0.5
        self.pre_event_buffer = 5  # 事件前缓冲秒数
        self.post_event_duration = 10  # 事件后持续秒数

        # 缓冲区
        self.frame_buffer = []
        self.max_buffer_size = self.pre_event_buffer * self.fps

        self.out = None
        self.is_recording = False
        self.event_frame_count = 0

        # 创建输出目录
        os.makedirs("recordings", exist_ok=True)

    def detect_event(self, frame):
        """检测是否发生事件"""
        results = self.model(frame, verbose=False)
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    if float(box.conf[0]) > self.conf_threshold:
                        return True, results
        return False, results

    def save_frame(self, frame):
        """保存帧到文件"""
        if self.out is not None:
            self.out.write(frame)

    def start_recording(self, filename):
        """开始录制"""
        filepath = f"recordings/{filename}"
        self.out = cv2.VideoWriter(
            filepath,
            self.fourcc,
            self.fps,
            (self.frame_width, self.frame_height)
        )
        print(f"开始录制：{filepath}")

        # 先写入缓冲区
        for buffered_frame in self.frame_buffer:
            self.out.write(buffered_frame)

    def stop_recording(self):
        """停止录制"""
        if self.out is not None:
            self.out.release()
            self.out = None
            print("录制结束")

    def run(self):
        """运行监控"""
        print("开始安防监控...按 q 退出")
        frame_count = 0

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame_count += 1

            # 检测事件
            has_event, results = self.detect_event(frame)

            # 绘制检测结果
            annotated_frame = results[0].plot()

            if has_event:
                if not self.is_recording:
                    # 触发事件，开始录制
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    self.start_recording(f"event_{timestamp}.mp4")
                    self.is_recording = True
                    self.event_frame_count = 0

                # 保存带标记的帧
                self.save_frame(annotated_frame)
                self.event_frame_count += 1

                # 检查是否录制完成
                if self.event_frame_count >= (self.pre_event_buffer + self.post_event_duration) * self.fps:
                    self.stop_recording()
                    self.is_recording = False
            else:
                if self.is_recording:
                    # 事件中，继续录制
                    self.save_frame(annotated_frame)
                    self.event_frame_count += 1

                    if self.event_frame_count >= (self.pre_event_buffer + self.post_event_duration) * self.fps:
                        self.stop_recording()
                        self.is_recording = False
                else:
                    # 无事件，维护缓冲区
                    self.frame_buffer.append(annotated_frame)
                    if len(self.frame_buffer) > self.max_buffer_size:
                        self.frame_buffer.pop(0)

            # 显示画面
            cv2.imshow('Security Monitor', annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                if self.is_recording:
                    self.stop_recording()
                break

        self.cap.release()
        cv2.destroyAllWindows()


# 使用
if __name__ == "__main__":
    recorder = SecurityRecorder(source=0)  # 或 RTSP 流
    recorder.run()
