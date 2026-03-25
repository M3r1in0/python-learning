import cv2

"""
cv2.imread(path, flags)：读取图像（0灰度，1彩色）

cv2.imshow(name, img)：显示图像

cv2.imwrite(path, img)：保存图像

cv2.VideoCapture(path/0)：读视频或摄像头
"""

# 读取图片,img是一个numpy.ndarray对象，默认是以BGR三通道读取图片数据（三维数组）
img = cv2.imread("images/1.jpg")
# 以灰度图像方式读取图片数据（二维数组）
img_gray = cv2.imread("cat.jpg",cv2.IMREAD_GRAYSCALE)
# 将读取图片转换为灰度
img2 =cv2.imread("images/1.jpg",cv2.IMREAD_GRAYSCALE)


# 展示图片
cv2.imshow("windows",img)
cv2.waitKey(0) #等待按键
cv2.destroyAllWindows() # 删除所有windows

cv2.imwrite("images/1_save.jpg", img)

# 读取视频
cap = cv2.VideoCapture("videos/1.mp4")
ret, frame = cap.read() # ret:读取是否成功，frame：读取成功为帧，读取失败则为None，这里每次read都只会读取一帧
print(ret)
cv2.imshow("windows", frame)
cv2.waitKey(0)
cap.release()

# 图像切片得到各自颜色通道的二维数组数据
b,g,r=cv2.split(img)
cv2.imshow("windows", b)
img = cv2.merge(b,g,r)

# 图片比例缩放
ret = cv2.resize(img,(0,0),fx=3,fy=1) #横向拉长三倍
ret2 = cv2.resize(img,(0,0),fx=3,fy=3) #图片扩大三倍