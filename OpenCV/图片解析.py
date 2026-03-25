# 读取图片,img是一个numpy.ndarray对象，默认是以BGR三通道读取图片数据（三维数组）
import cv2

img = cv2.imread("images/1.jpg")

# 检查图片是否成功读取
if img is None:
    print("错误：无法读取图片文件")
else:
    # 获取图像基本信息
    height, width, channels = img.shape
    data_type = img.dtype
    total_pixels = img.size
    
    print("=" * 50)
    print("图像基本信息:")
    print("=" * 50)
    print(f"图像分辨率: {width} x {height}")
    print(f"通道数: {channels}")
    print(f"数据类型: {data_type}")
    print(f"总像素数: {total_pixels}")
    print(f"图像大小: {img.nbytes} 字节")
    
    # 获取各颜色通道信息
    print("\n" + "=" * 50)
    print("颜色通道信息:")
    print("=" * 50)
    b, g, r = cv2.split(img)
    print(f"B通道 - 最小值: {b.min()}, 最大值: {b.max()}, 平均值: {b.mean():.2f}")
    print(f"G通道 - 最小值: {g.min()}, 最大值: {g.max()}, 平均值: {g.mean():.2f}")
    print(f"R通道 - 最小值: {r.min()}, 最大值: {r.max()}, 平均值: {r.mean():.2f}")
    
    # 显示图像
    cv2.imshow("原始图像", img)
    print("\n按任意键关闭图像窗口...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # 保存图像信息到文件
    with open("image_info.txt", "w", encoding="utf-8") as f:
        f.write("图像分析报告\n")
        f.write("=" * 30 + "\n")
        f.write(f"分辨率: {width} x {height}\n")
        f.write(f"通道数: {channels}\n")
        f.write(f"数据类型: {data_type}\n")
        f.write(f"总像素数: {total_pixels}\n")
        f.write(f"图像大小: {img.nbytes} 字节\n")
        f.write(f"B通道范围: {b.min()} ~ {b.max()}\n")
        f.write(f"G通道范围: {g.min()} ~ {g.max()}\n")
        f.write(f"R通道范围: {r.min()} ~ {r.max()}\n")
    
    print("\n图像信息已保存到 image_info.txt 文件中")