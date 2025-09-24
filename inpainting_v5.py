import cv2
import numpy as np
import easyocr
from deep_translator import GoogleTranslator
from PIL import Image, ImageDraw, ImageFont
import textwrap
import os
from tqdm import tqdm  # 用于显示进度条

# --- 全局配置 ---
INPUT_DIR = 'input_images'
OUTPUT_DIR = 'output_images'
FONT_PATH = 'fonts/Roboto/static/Roboto-Regular.ttf'  # 确保字体文件路径正确
SOURCE_LANG = 'zh-CN'
TARGET_LANG = 'ru'
MIN_FONT_SIZE = 10
# 支持的图片文件扩展名
VALID_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')


# --- 辅助函数 (无需修改) ---
def get_text_color_kmeans(image, bbox):
    try:
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        pts = np.array(bbox, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
        x, y, w, h = cv2.boundingRect(pts)
        crop = image[y:y + h, x:x + w]
        mask_crop = mask[y:y + h, x:x + w]
        masked_crop = cv2.bitwise_and(crop, crop, mask=mask_crop)
        pixels = masked_crop[mask_crop > 0]
        if len(pixels) < 10: return (0, 0, 0)
        pixels = np.float32(pixels)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        K = 2
        _, labels, centers = cv2.kmeans(pixels, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        counts = np.bincount(labels.flatten())
        text_cluster_index = np.argmin(counts)
        text_bgr_color = centers[text_cluster_index]
        return (int(text_bgr_color[2]), int(text_bgr_color[1]), int(text_bgr_color[0]))
    except Exception:
        return (0, 0, 0)


def find_optimal_font(text, font_path, max_width, max_height):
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


# --- 核心处理函数：处理单张图片 ---
def process_image(image_path, output_path, reader, translator):
    """
    对单张图片执行完整的“识别-擦除-翻译-重绘”流程。
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            print(f"  - 警告: 无法加载图片 {os.path.basename(image_path)}")
            return

        # 1. OCR识别
        results = reader.readtext(img)
        if not results:
            # 如果没有识别到文字，直接将原图复制到输出目录
            cv2.imwrite(output_path, img)
            # print(f"  - 未识别到文字，已复制原图。")
            return

        # 2. 擦除原图文字
        mask = np.zeros(img.shape[:2], dtype="uint8")
        for (bbox, _, _) in results:
            pts = np.array(bbox, dtype=np.int32)
            cv2.fillPoly(mask, [pts], 255)
        inpainted_img = cv2.inpaint(img, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

        # 3. 翻译并重绘
        pil_img = Image.fromarray(cv2.cvtColor(inpainted_img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        for (bbox, text, prob) in results:
            draw_color = get_text_color_kmeans(img, bbox)

            try:
                translated_text = translator.translate(text)
                if not translated_text: translated_text = text
            except Exception:
                translated_text = text

            top_left, _, bottom_right, _ = bbox
            box_width = bottom_right[0] - top_left[0]
            box_height = bottom_right[1] - top_left[1]

            font, wrapped_lines, line_height = find_optimal_font(translated_text, FONT_PATH, box_width, box_height)

            total_text_height = (len(wrapped_lines) - 1) * line_height + (
                font.getbbox(wrapped_lines[-1])[3] if wrapped_lines else 0)
            y_start = top_left[1] + (box_height - total_text_height) / 2

            current_y = y_start
            for line in wrapped_lines:
                line_width = font.getbbox(line)[2]
                x = top_left[0] + (box_width - line_width) / 2
                draw.text((x, current_y), line, font=font, fill=draw_color)
                current_y += line_height

        # 4. 保存结果
        final_img_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, final_img_cv)

    except Exception as e:
        print(f"  - 错误: 处理 {os.path.basename(image_path)} 时发生未知错误: {e}")


# --- 主执行入口 ---
if __name__ == "__main__":
    # 1. 检查并创建目录
    if not os.path.isdir(INPUT_DIR):
        print(f"错误: 输入目录 '{INPUT_DIR}' 不存在。请创建并放入图片。")
        exit()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"输入目录: '{INPUT_DIR}'")
    print(f"输出目录: '{OUTPUT_DIR}'")

    # 2. 初始化模型 (一次性加载，避免在循环中重复加载)
    print("正在初始化模型 (EasyOCR, Translator)，首次运行可能需要下载模型...")
    try:
        reader = easyocr.Reader(['ch_sim', 'en'])
        translator = GoogleTranslator(source=SOURCE_LANG, target=TARGET_LANG)
    except Exception as e:
        print(f"模型初始化失败: {e}")
        exit()
    print("模型初始化完成，开始批量处理...")

    # 3. 获取所有待处理的图片文件
    image_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(VALID_EXTENSIONS)]

    if not image_files:
        print(f"在 '{INPUT_DIR}' 目录中未找到任何支持的图片文件。")
        exit()

    # 4. 遍历文件并处理 (使用tqdm显示进度条)
    for filename in tqdm(image_files, desc="批量处理进度"):
        input_path = os.path.join(INPUT_DIR, filename)
        output_path = os.path.join(OUTPUT_DIR, filename)

        # 调用核心函数处理单张图片
        process_image(input_path, output_path, reader, translator)

    print(f"\n批量处理完成！共处理 {len(image_files)} 张图片。")