import cv2
import numpy as np

print("=== 视频光流法检测 ===")

# 读取视频文件
video_path = "videos/1.mp4"
cap = cv2.VideoCapture(video_path)

# 检查视频是否成功打开
if not cap.isOpened():
    print(f"错误：无法打开视频文件 {video_path}")
    exit()

# 获取视频基本信息
fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"视频信息:")
print(f"  - 分辨率: {width} x {height}")
print(f"  - 帧率: {fps:.1f} FPS")
print(f"  - 总帧数: {frame_count}")
print(f"  - 时长: {frame_count/fps:.1f} 秒")

# 读取前两帧
ret1, frame1 = cap.read()
ret2, frame2 = cap.read()

if not (ret1 and ret2):
    print("错误：无法读取视频帧")
    cap.release()
    exit()

print(f"\n成功读取第1帧和第2帧")

# 转换为灰度图像
gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

print("\n1. 稠密光流法 (Dense Optical Flow)")
# 使用Farneback算法计算稠密光流
flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0)

# 将光流可视化
magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])

# HSV颜色映射
hsv = np.zeros_like(frame1)
hsv[..., 1] = 255
hsv[..., 0] = angle * 180 / np.pi / 2  # 角度映射到色调
hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)  # 幅度映射到明度

flow_vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

print(f"   ✓ 已计算稠密光流场")
print(f"   ✓ 光流矩阵形状: {flow.shape}")
print(f"   ✓ 运动幅度范围: {magnitude.min():.2f} ~ {magnitude.max():.2f}")
print(f"   ✓ 平均运动强度: {magnitude.mean():.2f}")

print("\n2. 稀疏光流法 (Sparse Optical Flow)")
# Lucas-Kanade稀疏光流
feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
lk_params = dict(winSize=(15, 15), maxLevel=2, 
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

# 检测特征点
p0 = cv2.goodFeaturesToTrack(gray1, mask=None, **feature_params)

if p0 is not None:
    # 计算稀疏光流
    p1, st, err = cv2.calcOpticalFlowPyrLK(gray1, gray2, p0, None, **lk_params)
    
    # 选择跟踪成功的点
    good_new = p1[st == 1]
    good_old = p0[st == 1]
    
    print(f"   ✓ 检测到 {len(p0)} 个特征点")
    print(f"   ✓ 成功跟踪 {len(good_new)} 个点")
    print(f"   ✓ 跟踪成功率: {len(good_new)/len(p0)*100:.1f}%")
    
    # 绘制跟踪结果
    sparse_flow_img = frame1.copy()
    for i, (new, old) in enumerate(zip(good_new, good_old)):
        a, b = new.ravel().astype(int)
        c, d = old.ravel().astype(int)
        # 绘制运动轨迹线
        cv2.line(sparse_flow_img, (a, b), (c, d), (0, 255, 0), 2)
        # 绘制特征点位置
        cv2.circle(sparse_flow_img, (a, b), 5, (0, 0, 255), -1)
else:
    print("   ✗ 未检测到足够的特征点")
    sparse_flow_img = frame1.copy()

# 显示结果
cv2.imshow("第1帧", frame1)
cv2.imshow("第2帧", frame2)
cv2.imshow("稠密光流可视化", flow_vis)
cv2.imshow("稀疏光流跟踪", sparse_flow_img)

print("\n按任意键查看结果...")
cv2.waitKey(0)
cv2.destroyAllWindows()

# 保存结果
cv2.imwrite("images/video_optical_flow_dense.jpg", flow_vis)
cv2.imwrite("images/video_optical_flow_sparse.jpg", sparse_flow_img)

# 释放资源
cap.release()

print("\n=== 光流法视频分析总结 ===")
print("✓ 使用真实视频数据进行光流计算")
print("✓ 稠密光流提供全局运动信息")
print("✓ 稀疏光流提供精确的特征点跟踪")
print("✓ 适用于运动分析、目标跟踪等应用")
print("✓ 结果已保存到 images/ 目录")