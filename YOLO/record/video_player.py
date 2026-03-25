from ultralytics import YOLO
import cv2


class VideoPlayer:
    def __init__(self, video_path):
        self.model = YOLO("yolo11n.pt")
        self.cap = cv2.VideoCapture(video_path)

        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 30
        self.width = int(self.cap.get(3))
        self.height = int(self.cap.get(4))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.paused = False
        self.show_preview = True

        # 创建输出
        self.out = cv2.VideoWriter(
            "./videos/output.mp4",
            cv2.VideoWriter_fourcc(*'mp4v'),
            self.fps,
            (self.width, self.height)
        )

    def run(self):
        """运行播放器"""
        frame_count = 0

        while self.cap.isOpened():
            if not self.paused:
                ret, frame = self.cap.read()
                if not ret:
                    break

                frame_count += 1

                # 检测
                results = self.model(frame, verbose=False)
                annotated_frame = results[0].plot()

                # 保存
                self.out.write(annotated_frame)

                # 显示
                if self.show_preview:
                    # 添加帧数和状态信息
                    info_text = f"Frame: {frame_count}/{self.total_frames}"
                    status_text = "PAUSED" if self.paused else "PLAYING"

                    cv2.putText(annotated_frame, info_text, (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.putText(annotated_frame, status_text, (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                    cv2.imshow('Video Player', annotated_frame)

            # 键盘控制
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):  # 退出
                break
            elif key == ord('p'):  # 暂停/播放
                self.paused = not self.paused
            elif key == ord('s'):  # 截图
                screenshot_name = f"./screenshots/frame_{frame_count}.jpg"
                cv2.imwrite(screenshot_name, annotated_frame)
                print(f"截图已保存：{screenshot_name}")
            elif key == ord('h'):  # 隐藏/显示窗口
                self.show_preview = not self.show_preview
                if not self.show_preview:
                    cv2.destroyWindow('Video Player')
                print(f"预览窗口：{'开启' if self.show_preview else '关闭'}")

        # 清理
        self.cap.release()
        self.out.release()
        cv2.destroyAllWindows()

        print(f"\n处理完成！")
        print(f"总帧数：{frame_count}")
        print(f"输出文件：./videos/output.mp4")


# 使用
if __name__ == "__main__":
    player = VideoPlayer("./videos/input.mp4")
    player.run()
