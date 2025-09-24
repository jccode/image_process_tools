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


# --- 辅助函数 (颜色检测已升级) ---

def get_text_color_kmeans(image, bbox):
    """
    使用K-Means聚类算法分析边界框内文字的主要颜色。
    这种方法对于亮色文字/暗色背景和暗色文字/亮色背景都非常鲁棒。
    :param image: 原始OpenCV图像 (BGR)
    :param bbox: 文字的边界框 [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    :return: RGB格式的颜色元组
    """
    try:
        # 1. 精确裁剪出多边形区域
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        pts = np.array(bbox, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)

        # 获取包围矩形以提高效率
        x, y, w, h = cv2.boundingRect(pts)
        crop = image[y:y + h, x:x + w]
        mask_crop = mask[y:y + h, x:x + w]

        # 仅保留多边形内的像素
        masked_crop = cv2.bitwise_and(crop, crop, mask=mask_crop)

        # 2. 准备K-Means数据
        # 获取所有非黑色像素（即多边形内的像素）
        pixels = masked_crop[mask_crop > 0]
        if len(pixels) < 10:  # 如果像素太少，无法分析，返回默认黑色
            return (0, 0, 0)

        pixels = np.float32(pixels)

        # 3. 运行K-Means
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        K = 2  # 分为前景和背景两类
        _, labels, centers = cv2.kmeans(pixels, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

        # 4. 确定哪个簇是文字
        # 统计每个簇的像素数量
        counts = np.bincount(labels.flatten())

        # 启发式规则：像素数较少的簇是文字
        text_cluster_index = np.argmin(counts)

        # 获取文字簇的中心颜色（BGR格式）
        text_bgr_color = centers[text_cluster_index]

        # 5. 返回RGB格式的颜色
        return (int(text_bgr_color[2]), int(text_bgr_color[1]), int(text_bgr_color[0]))

    except Exception as e:
        print(f"K-Means颜色分析失败: {e}")
        return (0, 0, 0)  # 异常时返回黑色


def find_optimal_font(text, font_path, max_width, max_height):
    """
    寻找最佳字体大小并进行换行。
    (此函数与上一版相同，保持不变)
    """
    for size in range(int(max_height * 0.9), MIN_FONT_SIZE - 1, -1):
        font = ImageFont.truetype(font_path, size)
        avg_char_width = font.getbbox('A')[2]
        if avg_char_width == 0: continue
        chars_per_line = max(1, int(max_width / avg_char_width))
        wrapped_lines = textwrap.wrap(text, width=chars_per_line, break_long_words=True, break_on_hyphens=False)
        line_height = font.getbbox("A")[3] - font.getbbox("A")[1]
        total_height = len(wrapped_lines) * line_height * 1.2
        if total_height <= max_height:
            return font, wrapped_lines, line_height * 1.2
    font = ImageFont.truetype(font_path, MIN_FONT_SIZE)
    chars_per_line = max(1, int(max_width / (font.getbbox('A')[2] or 1)))
    wrapped_lines = textwrap.wrap(text, width=chars_per_line, break_long_words=True, break_on_hyphens=False)
    line_height = (font.getbbox("A")[3] - font.getbbox("A")[1]) * 1.2
    return font, wrapped_lines, line_height


# --- 主要流程 (仅修改了颜色检测函数的调用) ---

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
for (bbox, _, _) in results:
    pts = np.array(bbox, dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
inpainted_img = cv2.inpaint(img, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

# 4. 翻译并重绘
pil_img = Image.fromarray(cv2.cvtColor(inpainted_img, cv2.COLOR_BGR2RGB))
draw = ImageDraw.Draw(pil_img)

print("--- 开始处理 ---")
for (bbox, text, prob) in results:
    print(f"识别到原文: '{text}'")

    # 步骤1: 获取原文颜色 (使用全新的K-Means方法)
    draw_color = get_text_color_kmeans(img, bbox)
    print(f"检测到颜色 (RGB): {draw_color}")

    # 步骤2: 翻译
    try:
        translated_text = translator.translate(text)
        if not translated_text: translated_text = text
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
    total_text_height = (len(wrapped_lines) - 1) * line_height + (
        font.getbbox(wrapped_lines[-1])[3] if wrapped_lines else 0)
    y_start = top_left[1] + (box_height - total_text_height) / 2

    current_y = y_start
    for line in wrapped_lines:
        line_width = font.getbbox(line)[2]
        x = top_left[0] + (box_width - line_width) / 2
        draw.text((x, current_y), line, font=font, fill=draw_color)
        current_y += line_height

    print("-" * 20)

# 5. 显示和保存结果
final_img_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
cv2.imwrite('translated_result.png', final_img_cv)

plt.figure(figsize=(20, 10))
plt.subplot(1, 2, 1)
plt.title('Original Image')
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title('Translated Image (K-Means color detection)')
plt.imshow(cv2.cvtColor(final_img_cv, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()

print("--- 处理完成 ---")