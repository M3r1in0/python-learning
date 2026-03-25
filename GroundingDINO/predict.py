from groundingdino.util.inference import load_model, load_image, predict, annotate
import cv2

# 1. 加载模型
model = load_model("groundingdino/config/GroundingDINO_SwinT_OGC.py", "weights/groundingdino_swint_ogc.pth")

# 2. 加载图片
image_source, image = load_image("1.png")

# 3. 运行预测
boxes, logits, phrases = predict(
    model=model,
    image=image,
    caption="a blue cat . table .", # 你的描述
    box_threshold=0.35,
    text_threshold=0.25
)

# 4. 可视化并保存
annotated_frame = annotate(image_source=image_source, boxes=boxes, logits=logits, phrases=phrases)
cv2.imwrite("annotated_image.jpg", annotated_frame)