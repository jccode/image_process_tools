import cv2
import numpy as np
import easyocr
from deep_translator import GoogleTranslator
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import textwrap

# --- 配置区 ---
IMAGE_PATH = 'input_images/中文_01.jpg'  # <-- 替换为你的图片路径
FONT_PATH = 'fonts/Roboto/static/Roboto-Regular.ttf'  # <-- 替换为你下载的支持俄文的字体文件路径
SOURCE_LANG = 'zh-CN'  # 识别出的文字的源语言 (简体中文)
TARGET_LANG = 'ru'  # 要翻译成的目标语言 (俄文)
MIN_FONT_SIZE = 10  # 允许的最小字体大小


# --- 辅助函数 ---

def get_dominant_text_color(image, bbox):
    """
    分析边界框内文字的主要颜色。
    :param image: 原始OpenCV图像 (BGR)
    :param bbox: 文字的边界框 [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    :return: RGB格式的颜色元组
    """
    try:
        # 创建一个精确的蒙版
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        pts = np.array(bbox, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)

        # 裁剪出包含文字的区域以提高处理效率
        x, y, w, h = cv2.boundingRect(pts)
        crop = image[y:y + h, x:x + w]
        mask_crop = mask[y:y + h, x:x + w]

        if crop.size == 0:
            return (0, 0, 0)

        # 使用Otsu's二值化来更好地区分前景和背景
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray_crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # 结合原始蒙版和二值化结果，得到更精确的文字蒙版
        text_mask = cv2.bitwise_and(mask_crop, thresh)

        # 计算该蒙版区域的平均颜色
        mean_bgr = cv2.mean(crop, mask=text_mask)

        # cv2.mean返回(B, G, R, Alpha)，我们只需要BGR，并转换为整数RGB
        return (int(mean_bgr[2]), int(mean_bgr[1]), int(mean_bgr[0]))
    except Exception as e:
        print(f"颜色分析失败: {e}")
        return (0, 0, 0)  # 异常时返回黑色


def find_optimal_font(text, font_path, max_width, max_height):
    """
    寻找最佳字体大小并进行换行。
    返回字体对象、换行后的文本列表和行高。
    """
    # 从一个较大的估算字体大小开始向下搜索
    for size in range(int(max_height * 0.9), MIN_FONT_SIZE - 1, -1):
        font = ImageFont.truetype(font_path, size)

        # 计算一个字符大概占多少个“字符宽度”
        avg_char_width = font.getbbox('A')[2]
        if avg_char_width == 0: continue

        # 根据宽度估算每行能放多少个字符
        chars_per_line = max(1, int(max_width / avg_char_width))

        # 使用textwrap库进行自动换行
        wrapped_lines = textwrap.wrap(text, width=chars_per_line)

        # 计算换行后文本的总高度
        line_height = font.getbbox("A")[3] - font.getbbox("A")[1]
        total_height = len(wrapped_lines) * line_height * 1.2  # 1.2是行间距系数

        if total_height <= max_height:
            # 找到了一个合适的尺寸
            return font, wrapped_lines, line_height * 1.2

    # 如果都找不到，返回最小字体大小的结果
    font = ImageFont.truetype(font_path, MIN_FONT_SIZE)
    chars_per_line = max(1, int(max_width / (font.getbbox('A')[2] or 1)))
    wrapped_lines = textwrap.wrap(text, width=chars_per_line)
    line_height = (font.getbbox("A")[3] - font.getbbox("A")[1]) * 1.2
    return font, wrapped_lines, line_height


# --- 主要流程 ---

# 1. 初始化
reader = easyocr.Reader(['ch_sim', 'en'])
translator = GoogleTranslator(source=SOURCE_LANG, target=TARGET_LANG)

# 2. 加载和识别
img = cv2.imread(IMAGE_PATH)
if img is None:
    raise FileNotFoundError(f"无法找到或打开图片: {IMAGE_PATH}")
results = reader.readtext(img)

# 3. 擦除原图文字
mask = np.zeros(img.shape[:2], dtype="uint8")
for (bbox, text, prob) in results:
    pts = np.array(bbox, dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
inpainted_img = cv2.inpaint(img, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

# 4. 翻译并重绘
pil_img = Image.fromarray(cv2.cvtColor(inpainted_img, cv2.COLOR_BGR2RGB))
draw = ImageDraw.Draw(pil_img)

print("--- 开始处理 ---")
for (bbox, text, prob) in results:
    print(f"识别到原文: '{text}'")

    # 步骤1: 获取原文颜色 (RGB格式)
    draw_color = get_dominant_text_color(img, bbox)
    print(f"检测到颜色 (RGB): {draw_color}")

    # 步骤2: 翻译
    try:
        translated_text = translator.translate(text)
        if not translated_text: translated_text = text  # 翻译API可能返回None
        print(f"翻译结果: '{translated_text}'")
    except Exception as e:
        print(f"翻译失败: {e}")
        translated_text = text

    # 获取边界框尺寸
    top_left = bbox[0]
    bottom_right = bbox[2]
    box_width = bottom_right[0] - top_left[0]
    box_height = bottom_right[1] - top_left[1]

    # 步骤3: 寻找最佳字体和换行方案
    font, wrapped_lines, line_height = find_optimal_font(translated_text, FONT_PATH, box_width, box_height)
    print(f"使用字体大小: {font.size}, 分为 {len(wrapped_lines)} 行")

    # 步骤4: 计算绘制位置并绘制
    total_text_height = len(wrapped_lines) * line_height
    # 垂直居中绘制的起始y坐标
    y_start = top_left[1] + (box_height - total_text_height) / 2

    current_y = y_start
    for line in wrapped_lines:
        # 计算当前行的宽度，以进行水平居中
        line_width = font.getbbox(line)[2]
        x = top_left[0] + (box_width - line_width) / 2

        # 绘制文本
        draw.text((x, current_y), line, font=font, fill=draw_color)
        current_y += line_height

    print("-" * 20)

# 5. 显示和保存结果
final_img_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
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
