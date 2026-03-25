import cv2

print("=== 视频属性详解 ===\n")

# 打开视频文件
video_path = "videos/1.mp4"
cap = cv2.VideoCapture(video_path)

# 检查是否成功打开
if not cap.isOpened():
    print(f"无法打开视频: {video_path}")
    exit()

print("1. 基本视频属性:")
print("-" * 30)

# 获取各种视频属性
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))      # 帧宽度
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))    # 帧高度
fps = cap.get(cv2.CAP_PROP_FPS)                     # 帧率
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) # 总帧数

print(f"✓ 帧宽度 (FRAME_WIDTH): {width} 像素")
print(f"✓ 帧高度 (FRAME_HEIGHT): {height} 像素")
print(f"✓ 分辨率: {width} × {height}")
print(f"✓ 帧率 (FPS): {fps:.1f} 帧/秒")
print(f"✓ 总帧数: {frame_count} 帧")

print("\n2. 派生信息计算:")
print("-" * 30)
duration = frame_count / fps  # 视频时长（秒）
print(f"✓ 视频时长: {duration:.2f} 秒 ({duration/60:.2f} 分钟)")
print(f"✓ 每帧时间间隔: {1000/fps:.1f} 毫秒")

print("\n3. 实际应用场景:")
print("-" * 30)
print("📊 视频播放控制:")
print(f"   - 播放速度: {fps} FPS")
print(f"   - 等待时间: {int(1000/fps)} ms/frame")

print("\n📏 窗口和显示:")
print(f"   - 显示窗口大小: {width} × {height}")
print(f"   - 中心点坐标: ({width//2}, {height//2})")

print("\n🎯 坐标系统:")
print("   视频坐标系:")
print("   原点(0,0) ──────────────→ X轴(宽度)")
print("      │")
print("      │")
print("      ↓ Y轴(高度)")
print(f"   右下角坐标: ({width-1}, {height-1})")

print("\n4. 属性值的实际意义演示:")
print("-" * 30)

# 读取一帧来验证
ret, frame = cap.read()
if ret:
    actual_shape = frame.shape
    print(f"✓ 读取帧的实际形状: {actual_shape}")
    print(f"✓ 验证宽度匹配: {actual_shape[1]} vs {width} {'✓' if actual_shape[1]==width else '✗'}")
    print(f"✓ 验证高度匹配: {actual_shape[0]} vs {height} {'✓' if actual_shape[0]==height else '✗'}")
    
    # 显示带有标注的图像
    annotated_frame = frame.copy()
    
    # 在四个角和中心点画标记
    cv2.circle(annotated_frame, (0, 0), 10, (0, 0, 255), -1)          # 左上角
    cv2.circle(annotated_frame, (width-1, 0), 10, (0, 255, 0), -1)    # 右上角
    cv2.circle(annotated_frame, (0, height-1), 10, (255, 0, 0), -1)   # 左下角
    cv2.circle(annotated_frame, (width-1, height-1), 10, (255, 255, 0), -1)  # 右下角
    cv2.circle(annotated_frame, (width//2, height//2), 15, (0, 255, 255), -1)  # 中心
    
    # 添加文字标注
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(annotated_frame, f'Size: {width}x{height}', (10, 30), font, 1, (255, 255, 255), 2)
    cv2.putText(annotated_frame, f'FPS: {fps:.1f}', (10, 70), font, 1, (255, 255, 255), 2)
    
    cv2.imshow("Video Properties Demo", annotated_frame)
    print("\n显示带标注的视频帧，按任意键继续...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# 释放资源
cap.release()

print("\n=== 总结 ===")
print("🔴 FRAME_WIDTH:  视频宽度像素数")
print("🔴 FRAME_HEIGHT: 视频高度像素数") 
print("🔴 FPS:         每秒播放帧数")
print("🔵 这些属性决定了视频的基本特征和播放行为")