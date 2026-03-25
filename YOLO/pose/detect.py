from ultralytics import YOLO
import cv2
import torch
import numpy as np

# 加载 yolopose 模型
model = YOLO("../models/yolo11m-pose.pt")


# ============================================
# 方式 1: 图片姿态检测
# ============================================
def detect_image(image_path):
    """对图片进行姿态检测"""
    results = model(image_path, save=True)

    # ========== 展示 Results 对象的完整格式 ==========
    # print("\n" + "="*60)
    # print("Results 对象格式详解 (姿态估计 Pose)")
    # print("="*60)
    #
    # print(f"\n1. results 类型：{type(results)}")
    # print(f"   results 长度：{len(results)} (输入了几张图片就有几个结果)")
    #
    # # 遍历每个结果（通常列表只有一个元素）
    # for idx, result in enumerate(results):
    #     print(f"\n2. 第 {idx+1} 个 Result 对象:")
    #     print(f"   - 类型：{type(result)}")
    #     print(f"   - 原始图像尺寸：{result.orig_shape} (高，宽)")
    #     print(f"   - 图像路径：{result.path}")
    #     print(f"   - 处理耗时：{result.speed}")
    #
    #     print(f"\n3. 核心数据属性 (Pose 任务):")
    #     print(f"   - boxes: {result.boxes} (目标检测用，Pose 任务通常为 None)")
    #     print(f"   - keypoints: {result.keypoints} (姿态估计的核心数据!)")
    #     print(f"   - masks: {result.masks} (实例分割用，Pose 任务为 None)")
    #     print(f"   - probs: {result.probs} (图像分类用，Pose 任务为 None)")
    #
    #     if result.keypoints is not None:
    #         print(f"\n4. Keypoints 数据结构详解:")
    #         keypoints_data = result.keypoints.data
    #         print(f"   - 数据类型：{type(keypoints_data)}")
    #         print(f"   - 数据形状：{keypoints_data.shape}")
    #         print(f"     解读：[人数，17 个关键点，3 个值 (x, y, 置信度)]")
    #         print(f"   - 示例数据 (第 1 个人的前 3 个关键点):")
    #         if len(keypoints_data) > 0:
    #             first_person = keypoints_data[0]
    #             print(f"     * 鼻子索引 0: {first_person[0]} -> [x={first_person[0][0]:.1f}, y={first_person[0][1]:.1f}, conf={first_person[0][2]:.3f}]")
    #             print(f"     * 左眼索引 1: {first_person[1]} -> [x={first_person[1][0]:.1f}, y={first_person[1][1]:.1f}, conf={first_person[1][2]:.3f}]")
    #             print(f"     * 右眼索引 2: {first_person[2]} -> [x={first_person[2][0]:.1f}, y={first_person[2][1]:.1f}, conf={first_person[2][2]:.3f}]")
    #
    #         print(f"\n5. 与目标检测的对比:")
    #         print(f"   目标检测 boxes 格式：[N, 4] -> N 个目标，每个目标 4 个坐标 (x1,y1,x2,y2)")
    #         print(f"   姿态估计 keypoints 格式：[M, 17, 3] -> M 个人，每人 17 个点，每点 3 个值 (x,y,conf)")
    #
    # print("\n" + "="*60)
    # print("↑ 以上是 Result 对象的完整格式展示")
    # print("="*60 + "\n")
    # ============================================

    for result in results:
        # 获取关键点数据
        if result.keypoints is not None:
            # 获取关键点数据
            keypoints_data = result.keypoints.data  # 使用 data 而不是 xy
            print(f"检测到 {len(keypoints_data)} 个人物")
            print(f"关键点数据形状: {keypoints_data.shape if hasattr(keypoints_data, 'shape') else 'unknown'}")

            # 遍历每个检测到的人物
            for i, person_keypoints in enumerate(keypoints_data):
                print(f"\n人物 {i + 1}:")

                # 将张量转换为 numpy 数组（如果需要）
                if isinstance(person_keypoints, torch.Tensor):
                    person_keypoints = person_keypoints.cpu().numpy()

                # YOLO-Pose 的 17 个关键点索引:
                keypoint_names = [
                    '鼻子', '左眼', '右眼', '左耳', '右耳',
                    '左肩', '右肩', '左肘', '右肘', '左手腕',
                    '右手腕', '左髋', '右髋', '左膝', '右膝',
                    '左脚踝', '右脚踝'
                ]

                # 打印每个关键点的信息
                # 关键点格式可能是 [x, y, confidence] 或 [x, y]
                for j, kp in enumerate(person_keypoints):
                    if len(kp) >= 3:  # 如果有置信度
                        x, y, conf = kp[0], kp[1], kp[2]
                        if conf > 0.5:  # 只显示置信度高的关键点
                            print(f"  {keypoint_names[j]}: ({x:.1f}, {y:.1f}), 置信度：{conf:.3f}")
                    elif len(kp) >= 2:  # 如果只有坐标
                        x, y = kp[0], kp[1]
                        print(f"  {keypoint_names[j]}: ({x:.1f}, {y:.1f})")

            # 自动绘制结果（包含骨架和关键点）
            # annotated_frame = result.plot()
            # cv2.imshow('Pose Detection', annotated_frame)
            # cv2.waitKey(0)
            # cv2.destroyAllWindows()


# ============================================
# 方式 2: 视频/摄像头实时姿态检测
# ============================================
def detect_video(source=0):
    """对视频或摄像头进行实时姿态检测"""
    cap = cv2.VideoCapture(source)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO Pose 检测
        results = model(frame, verbose=False)

        for result in results:
            # 获取并绘制关键点
            if result.keypoints is not None:
                # 绘制带有关键点和骨架的结果
                annotated_frame = result.plot()

                # 如果需要自定义绘制，可以手动处理
                # annotated_frame = frame.copy()
                # keypoints_data = result.keypoints.data
                # for person_keypoints in keypoints_data:
                #     for kp in person_keypoints:
                #         if len(kp) >= 3 and kp[2] > 0.5:  # 有置信度且大于阈值
                #             x, y = int(kp[0]), int(kp[1])
                #             cv2.circle(annotated_frame, (x, y), 5, (0, 255, 0), -1)

                cv2.imshow('Real-time Pose Detection', annotated_frame)

        # 按 q 键退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ============================================
# 方式 3: 获取详细数据并自定义可视化
# ============================================
def detect_with_custom_plot(image_path):
    """自定义姿态检测和绘制"""
    results = model(image_path, verbose=False)

    for result in results:
        if result.keypoints is not None:
            img = result.orig_img.copy()  # 获取原始图像的副本
            keypoints_data = result.keypoints.data

            # 定义骨架连接（COCO 格式）
            skeleton = [
                [15, 13], [13, 11],  # 左腿
                [16, 14], [14, 12],  # 右腿
                [11, 12],  # 髋部连接
                [5, 11], [6, 12],  # 身体到髋
                [5, 6],  # 肩膀连接
                [5, 7], [7, 9],  # 左臂
                [6, 8], [8, 10],  # 右臂
                [1, 2], [0, 1], [0, 2],  # 头部
                [1, 3], [2, 4]  # 耳朵
            ]

            for person_keypoints in keypoints_data:
                # 将张量转换为 numpy 数组
                if isinstance(person_keypoints, torch.Tensor):
                    person_keypoints = person_keypoints.cpu().numpy()

                # 绘制关键点
                for i, kp in enumerate(person_keypoints):
                    if len(kp) >= 3:  # 如果有置信度
                        x, y, conf = kp[0], kp[1], kp[2]
                        if conf > 0.5:
                            # 绘制关键点圆圈
                            cv2.circle(img, (int(x), int(y)), 6, (0, 255, 0), -1)
                            # 绘制小圆圈表示置信度
                            cv2.circle(img, (int(x), int(y)), 10, (0, 255, 0), 2)
                    elif len(kp) >= 2:  # 如果只有坐标
                        x, y = kp[0], kp[1]
                        cv2.circle(img, (int(x), int(y)), 6, (0, 255, 0), -1)
                        cv2.circle(img, (int(x), int(y)), 10, (0, 255, 0), 2)

                # 绘制骨架连接线
                for point1_idx, point2_idx in skeleton:
                    # 检查两个关键点是否存在且有足够的置信度
                    if point1_idx < len(person_keypoints) and point2_idx < len(person_keypoints):
                        kp1 = person_keypoints[point1_idx]
                        kp2 = person_keypoints[point2_idx]

                        # 检查是否有足够的置信度
                        conf1_ok = len(kp1) < 3 or kp1[2] > 0.5
                        conf2_ok = len(kp2) < 3 or kp2[2] > 0.5

                        if conf1_ok and conf2_ok:
                            pt1 = (int(kp1[0]), int(kp1[1]))
                            pt2 = (int(kp2[0]), int(kp2[1]))
                            cv2.line(img, pt1, pt2, (255, 0, 0), 2)

            # cv2.imshow('Custom Plot', img)
            # cv2.waitKey(0)
            # cv2.destroyAllWindows()


# ============================================
# 方式 4: 白底背景 + 关键点/骨架
# ============================================
def detect_with_white_background(image_path, save_path=None):
    """在白底上绘制关键点和骨架，并保存图片"""
    import os
    from datetime import datetime
    
    results = model(image_path, verbose=False)

    for result in results:
        if result.keypoints is not None:
            # 获取原始图像尺寸
            orig_shape = result.orig_shape  # (高，宽)
            height, width = orig_shape
            
            # 创建纯白背景
            white_img = np.ones((height, width, 3), dtype=np.uint8) * 255
            
            keypoints_data = result.keypoints.data
            
            # 定义骨架连接（COCO 格式）
            skeleton = [
                [15, 13], [13, 11],  # 左腿
                [16, 14], [14, 12],  # 右腿
                [11, 12],  # 髋部连接
                [5, 11], [6, 12],  # 身体到髋
                [5, 6],  # 肩膀连接
                [5, 7], [7, 9],  # 左臂
                [6, 8], [8, 10],  # 右臂
                [1, 2], [0, 1], [0, 2],  # 头部
                [1, 3], [2, 4]  # 耳朵
            ]
            
            print(f"\n检测到 {len(keypoints_data)} 个人物")
            
            for person_idx, person_keypoints in enumerate(keypoints_data):
                # 将张量转换为 numpy 数组
                if isinstance(person_keypoints, torch.Tensor):
                    person_keypoints = person_keypoints.cpu().numpy()
                
                # 为每个人物使用不同颜色（HSL 色彩空间等间距取色）
                hue = (person_idx * 137.5) % 360  # 黄金角度，确保颜色区分明显
                color_blue = int(255 * (1 - abs(((hue / 60) % 4) - 2)))  # HSV 转 RGB 简化
                color_green = int(255 * (1 - abs(((hue / 60 + 2) % 4) - 2)))
                color_red = int(255 * (1 - abs(((hue / 60 + 4) % 4) - 2)))
                person_color = (color_red, color_green, color_blue)  # BGR 格式
                
                # 绘制关键点
                valid_keypoints = []  # 存储有效的关键点用于连线
                for i, kp in enumerate(person_keypoints):
                    if len(kp) >= 3:  # 如果有置信度
                        x, y, conf = kp[0], kp[1], kp[2]
                        if conf > 0.5:
                            # 绘制关键点圆圈（实心）
                            cv2.circle(white_img, (int(x), int(y)), 8, person_color, -1)
                            # 添加文字标签（关键点编号）
                            cv2.putText(white_img, str(i), (int(x)-5, int(y)-5),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)
                            valid_keypoints.append(i)
                    elif len(kp) >= 2:  # 如果只有坐标
                        x, y = kp[0], kp[1]
                        cv2.circle(white_img, (int(x), int(y)), 8, person_color, -1)
                        valid_keypoints.append(i)
                
                # 绘制骨架连接线
                for point1_idx, point2_idx in skeleton:
                    # 检查两个关键点是否都有效
                    if point1_idx in valid_keypoints and point2_idx in valid_keypoints:
                        kp1 = person_keypoints[point1_idx]
                        kp2 = person_keypoints[point2_idx]
                        
                        pt1 = (int(kp1[0]), int(kp1[1]))
                        pt2 = (int(kp2[0]), int(kp2[1]))
                        cv2.line(white_img, pt1, pt2, person_color, 3)
            
            # 显示结果
            # cv2.imshow('White Background Pose', white_img)
            # cv2.waitKey(0)
            
            # 保存图片
            if save_path is None:
                # 自动生成保存路径
                save_dir = "./runs/pose/white_bg"
                os.makedirs(save_dir, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                save_path = os.path.join(save_dir, f"white_pose_{timestamp}.png")
            
            cv2.imwrite(save_path, white_img)
            print(f"白底图片已保存到：{save_path}")
            
            cv2.destroyAllWindows()


# ============================================
# 方式 5: 白底 + 分色关键点（按身体部位）
# ============================================
def detect_with_colored_body_parts(image_path, save_path=None):
   """在白底上绘制关键点和骨架，不同身体部位使用不同颜色"""
   import os
   from datetime import datetime
   
   results = model(image_path, verbose=False)

   for result in results:
       if result.keypoints is not None:
           # 获取原始图像尺寸
           orig_shape = result.orig_shape  # (高，宽)
           height, width = orig_shape
           
           # 创建纯白背景
           white_img = np.ones((height, width, 3), dtype=np.uint8) * 255
           
           keypoints_data = result.keypoints.data
           
           # 定义骨架连接（COCO 格式）
           skeleton = [
               [15, 13], [13, 11],  # 左腿
               [16, 14], [14, 12],  # 右腿
               [11, 12],  # 髋部连接
               [5, 11], [6, 12],  # 身体到髋
               [5, 6],  # 肩膀连接
               [5, 7], [7, 9],  # 左臂
               [6, 8], [8, 10],  # 右臂
               [1, 2], [0, 1], [0, 2],  # 头部
               [1, 3], [2, 4]  # 耳朵
           ]
           
           # ========== 身体部位颜色映射（BGR 格式）==========
           # OpenCV 使用 BGR 而不是 RGB
           BODY_PART_COLORS = {
               # 头部区域 - 红色系
               'head': {
                   'indices': [0, 1, 2, 3, 4],  # 鼻子、左眼、右眼、左耳、右耳
                   'color': (0, 0, 255),  # 红色
                   'name': '头部'
               },
               # 躯干区域 - 蓝色系
               'torso': {
                   'indices': [5, 6, 11, 12],  # 左肩、右肩、左髋、右髋
                   'color': (255, 0, 0),  # 蓝色
                   'name': '躯干'
               },
               # 手臂区域 - 绿色系
               'arms': {
                   'indices': [7, 8, 9, 10],  # 左肘、右肘、左手腕、右手腕
                   'color': (0, 255, 0),  # 绿色
                   'name': '手臂'
               },
               # 腿部区域 - 黄色/青色系
               'legs': {
                   'indices': [13, 14, 15, 16],  # 左膝、右膝、左脚踝、右脚踝
                   'color': (0, 255, 255),  # 黄色
                   'name': '腿部'
               }
           }
           
           # 创建关键点索引到颜色的映射
           keypoint_colors = {}
           for part_name, part_info in BODY_PART_COLORS.items():
               for kp_idx in part_info['indices']:
                   keypoint_colors[kp_idx] = part_info['color']
           
           # 骨架连接线颜色映射（根据起始部位决定）
           SKELETON_COLORS = {
               (0, 1): (0, 0, 255),    # 鼻子 - 左眼 (头)
               (0, 2): (0, 0, 255),    # 鼻子 - 右眼 (头)
               (1, 2): (0, 0, 255),    # 左眼 - 右眼 (头)
               (1, 3): (0, 0, 255),    # 左眼 - 左耳 (头)
               (2, 4): (0, 0, 255),    # 右眼 - 右耳 (头)
               (5, 6): (255, 0, 0),    # 左肩 - 右肩 (躯干)
               (5, 7): (0, 255, 0),    # 左肩 - 左肘 (手臂)
               (6, 8): (0, 255, 0),    # 右肩 - 右肘 (手臂)
               (7, 9): (0, 255, 0),    # 左肘 - 左手腕 (手臂)
               (8, 10): (0, 255, 0),   # 右肘 - 右手腕 (手臂)
               (5, 11): (255, 0, 0),   # 左肩 - 左髋 (躯干)
               (6, 12): (255, 0, 0),   # 右肩 - 右髋 (躯干)
               (11, 12): (255, 0, 0),  # 左髋 - 右髋 (躯干)
               (11, 13): (0, 255, 255), # 左髋 - 左膝 (腿)
               (12, 14): (0, 255, 255), # 右髋 - 右膝 (腿)
               (13, 15): (0, 255, 255), # 左膝 - 左脚踝 (腿)
               (14, 16): (0, 255, 255), # 右膝 - 右脚踝 (腿)
           }
           
           print(f"\n检测到 {len(keypoints_data)} 个人物")
           
           for person_idx, person_keypoints in enumerate(keypoints_data):
               # 为每个人物分配一个主色调（用于文字标签）
               person_hue = (person_idx * 137.5) % 360
               label_color = (255, 0, 0)  # 默认蓝色标签
               
               # 将张量转换为 numpy 数组
               if isinstance(person_keypoints, torch.Tensor):
                   person_keypoints = person_keypoints.cpu().numpy()
               
               # 绘制关键点
               valid_keypoints = []  # 存储有效的关键点用于连线
               for i, kp in enumerate(person_keypoints):
                   if len(kp) >= 3:  # 如果有置信度
                       x, y, conf = kp[0], kp[1], kp[2]
                       if conf > 0.5:
                           # 获取该关键点对应的颜色
                           kp_color = keypoint_colors.get(i, (0, 0, 0))  # 默认黑色
                           
                           # 绘制关键点圆圈（实心，更大一些）
                           cv2.circle(white_img, (int(x), int(y)), 10, kp_color, -1)
                           
                           # 添加文字标签（关键点编号）
                           cv2.putText(white_img, str(i), (int(x)-6, int(y)-6),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 2)
                           
                           # 添加部位名称小字
                           part_name = ''
                           for name, info in BODY_PART_COLORS.items():
                               if i in info['indices']:
                                   part_name = info['name']
                                   break
                           if part_name:
                               cv2.putText(white_img, part_name, (int(x)-15, int(y)+15),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.3, (128, 128, 128), 1)
                           
                           valid_keypoints.append(i)
                   elif len(kp) >= 2:  # 如果只有坐标
                       x, y = kp[0], kp[1]
                       kp_color = keypoint_colors.get(i, (0, 0, 0))
                       cv2.circle(white_img, (int(x), int(y)), 10, kp_color, -1)
                       valid_keypoints.append(i)
               
               # 绘制骨架连接线（带颜色）
               for point1_idx, point2_idx in skeleton:
                   # 检查两个关键点是否都有效
                   if point1_idx in valid_keypoints and point2_idx in valid_keypoints:
                       kp1 = person_keypoints[point1_idx]
                       kp2 = person_keypoints[point2_idx]
                       
                       # 获取这条骨架的颜色
                       skeleton_key = (min(point1_idx, point2_idx), 
                                      max(point1_idx, point2_idx))
                       skel_color = SKELETON_COLORS.get(skeleton_key, (128, 128, 128))
                       
                       pt1 = (int(kp1[0]), int(kp1[1]))
                       pt2 = (int(kp2[0]), int(kp2[1]))
                       cv2.line(white_img, pt1, pt2, skel_color, 3)
           
           # 显示结果
           # cv2.imshow('Colored Body Parts Pose', white_img)
           # cv2.waitKey(0)
           
           # 保存图片
           if save_path is None:
               # 自动生成保存路径
               save_dir = "./runs/pose/colored_parts"
               os.makedirs(save_dir, exist_ok=True)
               timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
               save_path = os.path.join(save_dir, f"colored_pose_{timestamp}.png")
           
           cv2.imwrite(save_path, white_img)
           print(f"分色身体部位图片已保存到：{save_path}")
           
           # 打印颜色说明
           print("\n颜色说明:")
           print("  🔴 红色 (0,0,255)  : 头部（鼻子、眼睛、耳朵）")
           print("  🔵 蓝色 (255,0,0) : 躯干（肩膀、髋部）")
           print("  🟢 绿色 (0,255,0) : 手臂（手肘、手腕）")
           print("  🟡 黄色 (0,255,255): 腿部（膝盖、脚踝）")
           
           # cv2.destroyAllWindows()


# 使用示例
if __name__ == "__main__":
    # 选择使用方式:

    # 1. 检测图片（需要替换为实际图片路径）
    # detect_image("./images/8.jpg")

    # 2. 使用摄像头实时检测
    # detect_video(0)  # 0 表示默认摄像头

    # 3. 检测视频文件
    # detect_video("../videos/video.mp4")

    # 4. 自定义绘制（在原图上绘制）
    # detect_with_custom_plot("./images/1.jpg")
    
    # 5. 白底背景 + 关键点/骨架（推荐！）
    # detect_with_white_background("./images/8.jpg")
    
    # 6. 白底 + 分色关键点（按身体部位，更直观！）
   detect_with_colored_body_parts("./images/7.jpg")
