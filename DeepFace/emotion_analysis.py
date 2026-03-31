from deepface import DeepFace
import cv2
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np


def analyze_single_image(image_path):
    """
    分析单张图片的表情
    """
    try:
        # 使用DeepFace分析表情
        # actions=['emotion'] 表示只分析情绪，可以加快速度
        # enforce_detection=False 表示如果没检测到人脸也不报错
        result = DeepFace.analyze(
            img_path=image_path,
            actions=['emotion'],
            enforce_detection=False,
            silent=True  # 不打印详细日志
        )

        # result可能是一个列表（多个人脸），我们取第一个
        if isinstance(result, list):
            result = result[0]

        # 提取结果
        dominant_emotion = result['dominant_emotion']
        emotion_scores = result['emotion']

        print(f"图片: {image_path}")
        print(f"主导情绪: {dominant_emotion}")
        print("各情绪置信度:")
        for emotion, score in emotion_scores.items():
            print(f"  {emotion}: {score:.2f}%")

        return result

    except Exception as e:
        print(f"分析出错: {e}")
        return None


def visualize_result(image_path, result):
    """
    可视化分析结果
    """
    # 读取图片
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 获取人脸区域
    if 'region' in result:
        region = result['region']
        x, y, w, h = region['x'], region['y'], region['w'], region['h']

        # 绘制人脸框
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # 在框上添加表情标签
        label = f"{result['dominant_emotion']}: {result['emotion'][result['dominant_emotion']]:.1f}%"
        cv2.putText(img, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # 显示图片
    plt.figure(figsize=(10, 8))
    plt.imshow(img)
    plt.axis('off')
    plt.title(f"表情分析结果 - 主导情绪: {result['dominant_emotion']}")
    plt.show()


# 使用示例
if __name__ == "__main__":
    image_path = "test_face.jpg"  # 替换成你的图片路径
    result = analyze_single_image(image_path)

    if result:
        visualize_result(image_path, result)