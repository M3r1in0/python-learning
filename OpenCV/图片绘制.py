import cv2
import numpy as np

# 读取图片
img = cv2.imread("images/1.jpg")

# 检查图片是否成功读取
if img is None:
    print("错误：无法读取图片文件")
else:
    # 获取图像尺寸
    height, width = img.shape[:2]

    # 这两行代码是等价的：
    # height, width = img.shape[:2]  # 推荐写法
    # height, width = img.shape[0], img.shape[1]  # 冗长写法

    print(f"图像尺寸: {width} x {height}")
    
    # 创建图像副本用于绘制
    img_copy = img.copy()
    
    # 1. 画直线 - cv2.line(图像, 起点, 终点, 颜色, 线条粗细)
    cv2.line(img_copy, (50, 50), (200, 200), (0, 255, 0), 3)  # 绿色线条
    
    # 2. 画矩形 - cv2.rectangle(图像, 左上角, 右下角, 颜色, 线条粗细)
    cv2.rectangle(img_copy, (300, 100), (450, 250), (255, 0, 0), 2)  # 蓝色矩形
    
    # 3. 画圆形 - cv2.circle(图像, 圆心, 半径, 颜色, 线条粗细)
    cv2.circle(img_copy, (100, 300), 50, (0, 0, 255), -1)  # 红色实心圆
    
    # 4. 画椭圆 - cv2.ellipse(图像, 圆心, (长轴, 短轴), 旋转角度, 起始角度, 结束角度, 颜色, 线条粗细)
    cv2.ellipse(img_copy, (400, 400), (80, 40), 45, 0, 360, (255, 255, 0), 2)  # 黄色椭圆
    
    # 5. 画多边形
    pts = np.array([[250, 350], [300, 300], [350, 350], [300, 400]], np.int32)
    pts = pts.reshape((-1, 1, 2))
    cv2.polylines(img_copy, [pts], True, (255, 0, 255), 2)  # 紫色多边形
    
    # 6. 添加文字
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img_copy, 'Hello OpenCV!', (50, 450), font, 1, (255, 255, 255), 2, cv2.LINE_AA)
    
    # 显示原图和绘制后的图像
    cv2.imshow("原图", img)
    cv2.imshow("绘制图形", img_copy)
    
    print("按任意键关闭所有窗口...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # 保存绘制结果
    cv2.imwrite("images/draw_result.jpg", img_copy)
    print("绘制结果已保存为 images/draw_result.jpg")