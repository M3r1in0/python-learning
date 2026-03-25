import cv2
import numpy as np

print("=== 光流法：视频 vs 单图片 ===\n")

# 读取原始图片
img = cv2.imread("images/1.jpg")
if img is None:
    print("错误：无法读取图片文件")
    exit()

print("1. 视频光流法（推荐用法）")
print("-" * 40)

# 模拟视频序列：创建两帧有运动的图像
frame1 = img.copy()
# 创建第二帧（模拟相机移动）
M = np.float32([[1, 0, 8], [0, 1, 5]])  # 平移变换
frame2 = cv2.warpAffine(frame1, M, (frame1.shape[1], frame1.shape[0]))

# 视频光流计算
gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

flow_video = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
mag_video, _ = cv2.cartToPolar(flow_video[..., 0], flow_video[..., 1])

print(f"✓ 成功计算视频光流")
print(f"✓ 检测到运动区域: {(mag_video > 1).sum()} 像素")
print(f"✓ 平均运动幅度: {mag_video.mean():.2f}")

print("\n2. 单图片光流法（特殊应用）")
print("-" * 40)

# 单图片光流的典型应用：纹理分析
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 使用Sobel算子近似光流（梯度方向）
grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

# 计算梯度幅值和方向（类似于光流场）
magnitude = np.sqrt(grad_x**2 + grad_y**2)
angle = np.arctan2(grad_y, grad_x)

print(f"✓ 纹理梯度分析完成")
print(f"✓ 边缘强度范围: {magnitude.min():.2f} ~ {magnitude.max():.2f}")
print(f"✓ 主要边缘方向: {np.degrees(angle[magnitude > magnitude.mean()].mean()):.1f}°")

print("\n3. 实际应用场景对比")
print("-" * 40)
print("🎥 视频光流法适用于：")
print("   • 运动目标检测与跟踪")
print("   • 视频稳定化")
print("   • 人群行为分析")
print("   • 相机运动估计")

print("\n🖼️ 单图片光流法适用于：")
print("   • 纹理特征提取")
print("   • 边缘方向分析")
print("   • 图像质量评估")
print("   • 预处理步骤中的梯度分析")

# 可视化结果
# 视频光流可视化
hsv_video = np.zeros_like(frame1)
hsv_video[..., 1] = 255
hsv_video[..., 0] = (np.degrees(angle) + 180) % 180 / 2
hsv_video[..., 2] = cv2.normalize(mag_video, None, 0, 255, cv2.NORM_MINMAX)
flow_vis_video = cv2.cvtColor(hsv_video, cv2.COLOR_HSV2BGR)

# 单图片梯度可视化
hsv_single = np.zeros_like(img)
hsv_single[..., 1] = 255
hsv_single[..., 0] = (np.degrees(angle) + 180) % 180 / 2
hsv_single[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
flow_vis_single = cv2.cvtColor(hsv_single, cv2.COLOR_HSV2BGR)

# 显示对比
cv2.imshow("原始图像", img)
cv2.imshow("视频光流效果", flow_vis_video)
cv2.imshow("单图梯度分析", flow_vis_single)

print("\n按任意键查看可视化结果...")
cv2.waitKey(0)
cv2.destroyAllWindows()

# 保存结果
cv2.imwrite("images/video_flow_result.jpg", flow_vis_video)
cv2.imwrite("images/single_image_gradient.jpg", flow_vis_single)

print("\n=== 总结 ===")
print("🔴 光流法本质上需要时间序列信息")
print("🟢 视频应用是其主要和最有效的用途")
print("🟡 单图片应用是对光流概念的扩展运用")
print("🔵 两者都基于像素强度变化的分析原理")