import cv2
import numpy as np
import easyocr
from deep_translator import GoogleTranslator, YandexTranslator
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

# --- 配置区 ---
# 请将这里的路径和语言替换为你自己的设置
IMAGE_PATH = 'input_images/中文_01.jpg'  # <-- 替换为你的图片路径
FONT_PATH = 'fonts/Roboto/static/Roboto-Regular.ttf'  # <-- 替换为你下载的支持俄文的字体文件路径
SOURCE_LANG = 'zh-CN'  # 识别出的文字的源语言 (简体中文)
TARGET_LANG = 'ru'  # 要翻译成的目标语言 (俄文)


# --- 1. 初始化工具 ---
# 初始化OCR Reader
reader = easyocr.Reader(['ch_sim', 'en'])  # 加载中文和英文模型

# 初始化翻译器
translator = GoogleTranslator(source=SOURCE_LANG, target=TARGET_LANG)

# --- 2. 加载和识别文字 ---
img = cv2.imread(IMAGE_PATH)
if img is None:
    raise FileNotFoundError(f"无法找到或打开图片: {IMAGE_PATH}")

# OCR识别
results = reader.readtext(img)

# --- 3. 擦除原图上的所有文字 (Inpainting) ---
# 创建一个遮罩 (mask)
mask = np.zeros(img.shape[:2], dtype="uint8")
for (bbox, text, prob) in results:
    # 获取边界框坐标
    (top_left, top_right, bottom_right, bottom_left) = bbox
    top_left = tuple(map(int, top_left))
    bottom_right = tuple(map(int, bottom_right))
    # 在遮罩上绘制白色矩形来覆盖文字
    cv2.rectangle(mask, top_left, bottom_right, 255, -1)

# 使用inpaint算法修复图像，生成干净的背景
# 增加一点修复半径可以更好地处理边缘
inpainted_img = cv2.inpaint(img, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

# --- 4. 翻译文字并写回图片 ---
# 将OpenCV图像 (BGR) 转换为Pillow图像 (RGB) 以便绘制文字
pil_img = Image.fromarray(cv2.cvtColor(inpainted_img, cv2.COLOR_BGR2RGB))
draw = ImageDraw.Draw(pil_img)

print("--- 开始处理 ---")
for (bbox, text, prob) in results:
    # 打印原始信息
    print(f"识别到原文: '{text}'")

    # 翻译文字
    try:
        translated_text = translator.translate(text)
        print(f"翻译结果: '{translated_text}'")
    except Exception as e:
        print(f"翻译失败: {e}")
        translated_text = text  # 翻译失败则使用原文

    # 获取文字的原始边界框
    (top_left, _, bottom_right, _) = bbox
    box_width = bottom_right[0] - top_left[0]
    box_height = bottom_right[1] - top_left[1]

    # --- 核心步骤：动态调整字体大小以适应原始框 ---
    font_size = int(box_height * 0.8)  # 初始字体大小估计
    # 如果font_size为0, 则跳过
    if font_size <= 0:
        continue

    font = ImageFont.truetype(FONT_PATH, font_size)

    # 如果文本太长，减小字体大小直到它适合框的宽度
    # (这是一个简化的逻辑，更复杂的可以做换行处理)
    while font.getbbox(translated_text)[2] > box_width and font_size > 8:
        font_size -= 1
        font = ImageFont.truetype(FONT_PATH, font_size)

    # 计算文本绘制位置（使其在框内居中）
    text_width, text_height = font.getbbox(translated_text)[2:]
    x = top_left[0] + (box_width - text_width) / 2
    y = top_left[1] + (box_height - text_height) / 2

    # 在图像上绘制翻译后的文本 (黑色字体)
    draw.text((x, y), translated_text, font=font, fill=(0, 0, 0))
    print("-" * 20)

# --- 5. 显示和保存结果 ---
# 将Pillow图像转回OpenCV格式以便显示
final_img_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

# 保存最终的图片
cv2.imwrite('translated_result.png', final_img_cv)

# 使用matplotlib并排显示对比图
plt.figure(figsize=(20, 10))
plt.subplot(1, 2, 1)
plt.title('Original Image')
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title('Translated Image')
plt.imshow(cv2.cvtColor(final_img_cv, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.show()
print("--- 处理完成 ---")