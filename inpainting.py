import cv2
import numpy as np
import easyocr
import matplotlib.pyplot as plt

# --- 1. 初始化和加载 ---
# 加载图片
image_path = 'input_images/中文_01.jpg'  # <-- 替换为你的图片路径
img = cv2.imread(image_path)

# 初始化 EasyOCR Reader，指定语言（例如'ch_sim'为简体中文, 'en'为英文）
# 可以同时指定多种语言: ['ch_sim', 'en']
reader = easyocr.Reader(['en'])

# --- 2. 文字检测与识别 (OCR) ---
# 在图片上进行OCR
results = reader.readtext(img)

# 创建一个与原图一样大小的遮罩 (mask)，初始化为全黑
mask = np.zeros(img.shape[:2], dtype="uint8")

# --- 3. 遍历识别结果并创建遮罩 ---
print("识别到的文字和坐标：")
for (bbox, text, prob) in results:
    # bbox 是一个包含4个点的列表，例如 [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
    # 我们可以通过这些点找到一个包围它们的最小矩形
    (top_left, top_right, bottom_right, bottom_left) = bbox
    top_left = tuple(map(int, top_left))
    bottom_right = tuple(map(int, bottom_right))

    # 打印信息
    print(f"  - 文字: '{text}', 坐标: {top_left} -> {bottom_right}")

    # 在遮罩上绘制一个白色的实心矩形来覆盖文字区域
    # 为了确保完全覆盖，可以给矩形增加一点padding
    padding = 2
    cv2.rectangle(mask, (top_left[0] - padding, top_left[1] - padding),
                  (bottom_right[0] + padding, bottom_right[1] + padding), 255, -1)

# --- 4. 图像修复 (Inpainting) ---
# 使用OpenCV的inpaint函数，传入原图、遮罩和修复算法
# cv2.INPAINT_TELEA 是一种效果比较好的经典算法
inpainted_img = cv2.inpaint(img, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

# --- 5. 显示结果 ---
# OpenCV使用BGR色彩空间，Matplotlib使用RGB，需要转换
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
inpainted_img_rgb = cv2.cvtColor(inpainted_img, cv2.COLOR_BGR2RGB)

# 使用matplotlib并排显示
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.title('Original Image')
plt.imshow(img_rgb)
plt.axis('off')

plt.subplot(1, 3, 2)
plt.title('Text Mask')
plt.imshow(mask_rgb)
plt.axis('off')

plt.subplot(1, 3, 3)
plt.title('Inpainted Image')
plt.imshow(inpainted_img_rgb)
plt.axis('off')

plt.show()

# 如果想保存结果
cv2.imwrite('inpainted_result.jpg', inpainted_img)
