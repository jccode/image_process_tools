import cv2
import numpy as np
import easyocr
from deep_translator import GoogleTranslator
from PIL import Image, ImageDraw, ImageFont, ImageEnhance
import textwrap
import os
import argparse
from tqdm import tqdm

# --- 全局配置 ---#
INPUT_DIR = 'input_images'
OUTPUT_DIR = 'output_images_combined'
FONT_PATH = 'fonts/Roboto/static/Roboto-Regular.ttf'  # 确保字体文件路径正确
SOURCE_LANG = 'zh-CN'
TARGET_LANG = 'ru'
MIN_FONT_SIZE = 10
WATERMARK_TYPE = 'text'
TEXT_WATERMARK = "© YaoMeng"  # 水印文字
WATERMARK_FONT_SIZE = 40  # 字体大小
TEXT_COLOR = (255, 255, 255)  # 水印文字颜色 (R, G, B)
WATERMARK_IMAGE_PATH = 'watermark.png'  # 水印图片路径
SCALE_RATIO = 0.15
OPACITY = 0.5  # 水印不透明度
POSITION = 'bottom-right'  # 水印位置
MARGIN = 20  # 水印与图片边缘的距离
BORDER_COLOR = 'yellow'  # 边框颜色
BORDER_PERCENTAGE = 0.03  # 边框粗细占图片宽度的百分比
# 支持的图片文件扩展名
VALID_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')


# --- 辅助函数 (来自三个文件的关键功能) ---#

def get_text_color_kmeans(image, bbox):
    """获取文字颜色"""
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
    """寻找最优字体大小"""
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


def get_average_corner_color(image, sample_size=10):
    """获取图片四个角落的平均颜色"""
    img_width, img_height = image.size

    # 定义四个角落的采样区域
    corners = [
        (0, 0),  # 左上
        (img_width - sample_size, 0),  # 右上
        (0, img_height - sample_size),  # 左下
        (img_width - sample_size, img_height - sample_size)  # 右下
    ]

    total_r, total_g, total_b, total_a = 0, 0, 0, 0
    pixel_count = 0

    # 遍历四个角落并采样
    for x, y in corners:
        # 获取每个角落的子区域
        corner_region = image.crop((x, y, x + sample_size, y + sample_size))

        # 遍历子区域中的像素
        for px_x in range(corner_region.width):
            for px_y in range(corner_region.height):
                pixel = corner_region.getpixel((px_x, px_y))

                if image.mode == 'RGB':
                    total_r += pixel[0]
                    total_g += pixel[1]
                    total_b += pixel[2]
                elif image.mode == 'RGBA':
                    total_r += pixel[0]
                    total_g += pixel[1]
                    total_b += pixel[2]
                    total_a += pixel[3]
                pixel_count += 1

    if pixel_count == 0:
        return (255, 255, 255) if image.mode == 'RGB' else (255, 255, 255, 255)

    avg_r = total_r // pixel_count
    avg_g = total_g // pixel_count
    avg_b = total_b // pixel_count

    if image.mode == 'RGBA':
        avg_a = total_a // pixel_count
        return (avg_r, avg_g, avg_b, avg_a)
    else:
        return (avg_r, avg_g, avg_b)


def get_position(base_size, element_size, position, margin):
    """计算水印的位置坐标"""
    base_width, base_height = base_size
    element_width, element_height = element_size

    if position == 'top-left':
        return (margin, margin)
    elif position == 'top-right':
        return (base_width - element_width - margin, margin)
    elif position == 'bottom-left':
        return (margin, base_height - element_height - margin)
    elif position == 'center':
        return (int((base_width - element_width) / 2), int((base_height - element_height) / 2))
    else:  # 默认 'bottom-right'
        return (base_width - element_width - margin, base_height - element_height - margin)


# --- 核心处理函数 ---#

def inpaint_and_translate(image_path, reader, translator):
    """第一步：图片修复和翻译文字"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            print(f"  - 警告: 无法加载图片 {os.path.basename(image_path)}")
            return None

        # 1. OCR识别
        results = reader.readtext(img)
        if not results:
            # 如果没有识别到文字，直接返回原图
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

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
                print(f"  - 翻译: 原文本: {text} 翻译为: {translated_text}")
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

        return pil_img

    except Exception as e:
        print(f"  - 错误: 处理 {os.path.basename(image_path)} 时发生未知错误: {e}")
        return None


def resize_and_add_border(image, border_color=BORDER_COLOR, border_percentage=BORDER_PERCENTAGE):
    """第二步：调整图片比例为3:4并添加边框"""
    try:
        if image.mode == 'RGBA':
            # 如果是RGBA模式，先转为RGB进行处理
            image = image.convert('RGB')

        original_width, original_height = image.size
        target_ratio = 3 / 4  # 宽:高

        # 计算目标高度，以原始宽度为基准
        target_height = int(round(original_width * 4 / 3))

        processed_img = None

        # 裁剪或填充逻辑
        if original_height < target_height:
            # 图片比较"宽"，需要填充上下
            # 自动识别背景色
            background_color = get_average_corner_color(image)
            processed_img = Image.new('RGB', (original_width, target_height), background_color)
            # 计算粘贴位置（水平居中，垂直居中）
            paste_x = 0
            paste_y = (target_height - original_height) // 2
            processed_img.paste(image, (paste_x, paste_y))

        else:
            # 图片比较"高"或正好是 3:4，需要裁剪上下
            # 计算裁剪区域
            crop_left = 0
            crop_right = original_width
            # 裁剪高度为 target_height
            crop_top = (original_height - target_height) // 2
            crop_bottom = crop_top + target_height
            processed_img = image.crop((crop_left, crop_top, crop_right, crop_bottom))

        # 添加边框
        if processed_img:
            border_size = int(round(original_width * border_percentage))
            if border_size < 1:  # 确保边框至少有1像素
                border_size = 1

            # 创建一个更大的画布来放置带边框的图片
            final_width = processed_img.width + 2 * border_size
            final_height = processed_img.height + 2 * border_size

            final_img = Image.new('RGB', (final_width, final_height), border_color)

            # 将处理后的图片粘贴到新画布的中央
            final_img.paste(processed_img, (border_size, border_size))

            return final_img
        else:
            return image

    except Exception as e:
        print(f"  - 错误: 调整图片大小和添加边框时发生错误: {e}")
        return image


def add_watermark(image):
    """第三步：添加水印"""
    try:
        # 转换为RGBA模式以处理透明度
        if image.mode != 'RGBA':
            image = image.convert("RGBA")

        # 创建一个与主图片同样大小的透明图层，用于绘制水印
        watermark_layer = Image.new("RGBA", image.size, (255, 255, 255, 0))
        margin = int(round(image.width * BORDER_PERCENTAGE)) + 10

        if WATERMARK_TYPE == 'text':
            # 处理文字水印
            font = ImageFont.truetype(FONT_PATH, WATERMARK_FONT_SIZE)
            draw = ImageDraw.Draw(watermark_layer)

            # 获取文字的边界框大小
            _, _, text_width, text_height = draw.textbbox((0, 0), TEXT_WATERMARK, font=font)

            # 计算位置
            pos = get_position(image.size, (text_width, text_height), POSITION, margin)

            # 设置带透明度的颜色
            final_text_color = TEXT_COLOR + (int(255 * OPACITY),)

            # 在透明图层上绘制文字
            draw.text(pos, TEXT_WATERMARK, font=font, fill=final_text_color)

        elif WATERMARK_TYPE == 'image':
            # 处理图片水印
            if os.path.exists(WATERMARK_IMAGE_PATH):
                watermark_image = Image.open(WATERMARK_IMAGE_PATH).convert("RGBA")

                # 调整水印图片大小
                base_width, _ = image.size
                new_watermark_width = int(base_width * SCALE_RATIO)
                ratio = new_watermark_width / watermark_image.width
                new_watermark_height = int(watermark_image.height * ratio)
                watermark_image = watermark_image.resize((new_watermark_width, new_watermark_height),
                                                         Image.Resampling.LANCZOS)

                # 调整图片水印透明度
                if OPACITY < 1.0:
                    alpha = watermark_image.getchannel('A')
                    alpha = ImageEnhance.Brightness(alpha).enhance(OPACITY)
                    watermark_image.putalpha(alpha)

                # 计算位置
                pos = get_position(image.size, watermark_image.size, POSITION, margin)

                # 在透明图层上粘贴水印图片
                watermark_layer.paste(watermark_image, pos, watermark_image)
            else:
                print(f"  - 警告: 找不到水印图片 {WATERMARK_IMAGE_PATH}")

        # 将水印图层复合到主图片上
        watermarked_image = Image.alpha_composite(image, watermark_layer)

        # 转换为RGB模式以保存
        final_image = watermarked_image.convert("RGB")

        return final_image

    except Exception as e:
        print(f"  - 错误: 添加水印时发生错误: {e}")
        return image


# --- 主函数：整合所有功能 ---#

def process_image_complete(image_path, output_path, reader, translator, enable_resize_border=True):
    """
    完整处理单张图片的流程：
    1. 图片修复+自动翻译
    2. 图片自动补全比例+边框 (可选)
    3. 添加水印
    
    Args:
        image_path: 输入图片路径
        output_path: 输出图片路径
        reader: EasyOCR reader对象
        translator: 翻译器对象
        enable_resize_border: 是否启用调整比例和添加边框功能
    """
    try:
        print(f"处理图片: {os.path.basename(image_path)}")
        
        # 第一步：图片修复和翻译
        print("  - 执行图片修复和文字翻译...")
        inpainted_img = inpaint_and_translate(image_path, reader, translator)
        if inpainted_img is None:
            # 如果第一步失败，尝试直接打开原图进行后续处理
            inpainted_img = Image.open(image_path).convert('RGB')
            print("  - 已使用原图进行后续处理")

        # 第二步：调整图片比例并添加边框 (可选)
        if enable_resize_border:
            print("  - 调整图片比例并添加边框...")
            resize_img = resize_and_add_border(inpainted_img)
        else:
            print("  - 跳过调整图片比例和添加边框步骤")
            resize_img = inpainted_img

        # 第三步：添加水印
        print("  - 添加水印...")
        final_img = add_watermark(resize_img)

        # 保存最终结果
        final_img.save(output_path, quality=95)
        print(f"  - 已保存至: {os.path.basename(output_path)}")

    except Exception as e:
        print(f"  - 错误: 处理图片时发生错误: {e}")


# --- 批量处理入口 ---#

def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='图片处理工具：OCR识别、翻译、调整比例、添加边框和水印',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用默认配置
  python combined_image_processor.py
  
  # 指定输入输出目录
  python combined_image_processor.py --input-dir ./my_images --output-dir ./processed
  
  # 指定目标语言和水印文字
  python combined_image_processor.py --target-lang en --text-watermark "© MyBrand"
  
  # 禁用调整比例和边框功能
  python combined_image_processor.py --no-resize-border
  
  # 组合使用多个参数
  python combined_image_processor.py --input-dir ./input --output-dir ./output --target-lang ja --text-watermark "© 2024" --no-resize-border
        """
    )
    
    parser.add_argument(
        '--input-dir',
        type=str,
        default=INPUT_DIR,
        help=f'输入图片目录 (默认: {INPUT_DIR})'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default=OUTPUT_DIR,
        help=f'输出图片目录 (默认: {OUTPUT_DIR})'
    )
    
    parser.add_argument(
        '--target-lang',
        type=str,
        default=TARGET_LANG,
        help=f'目标翻译语言代码，如: en, ru, ja, ko 等 (默认: {TARGET_LANG})'
    )
    
    parser.add_argument(
        '--source-lang',
        type=str,
        default=SOURCE_LANG,
        help=f'源语言代码 (默认: {SOURCE_LANG})'
    )
    
    parser.add_argument(
        '--text-watermark',
        type=str,
        default=TEXT_WATERMARK,
        help=f'水印文字内容 (默认: {TEXT_WATERMARK})'
    )
    
    parser.add_argument(
        '--watermark-type',
        type=str,
        choices=['text', 'image'],
        default=WATERMARK_TYPE,
        help=f'水印类型: text 或 image (默认: {WATERMARK_TYPE})'
    )
    
    parser.add_argument(
        '--watermark-opacity',
        type=float,
        default=OPACITY,
        help=f'水印不透明度 (0.0-1.0) (默认: {OPACITY})'
    )
    
    parser.add_argument(
        '--no-resize-border',
        action='store_true',
        help='禁用调整图片比例(3:4)和添加边框功能'
    )
    
    parser.add_argument(
        '--border-color',
        type=str,
        default=BORDER_COLOR,
        help=f'边框颜色 (默认: {BORDER_COLOR})'
    )
    
    parser.add_argument(
        '--border-percentage',
        type=float,
        default=BORDER_PERCENTAGE,
        help=f'边框粗细占图片宽度的百分比 (默认: {BORDER_PERCENTAGE})'
    )
    
    return parser.parse_args()


if __name__ == "__main__":
    # 解析命令行参数
    args = parse_arguments()
    
    # 使用命令行参数覆盖全局配置
    input_dir = args.input_dir
    output_dir = args.output_dir
    target_lang = args.target_lang
    source_lang = args.source_lang
    text_watermark = args.text_watermark
    watermark_type = args.watermark_type
    opacity = args.watermark_opacity
    enable_resize_border = not args.no_resize_border
    border_color = args.border_color
    border_percentage = args.border_percentage
    
    # 更新全局变量以供其他函数使用
    TEXT_WATERMARK = text_watermark
    WATERMARK_TYPE = watermark_type
    OPACITY = opacity
    BORDER_COLOR = border_color
    BORDER_PERCENTAGE = border_percentage
    
    # 检查并创建目录
    if not os.path.isdir(input_dir):
        print(f"错误: 输入目录 '{input_dir}' 不存在。请创建并放入图片。")
        exit()
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("图片处理配置:")
    print(f"  输入目录: '{input_dir}'")
    print(f"  输出目录: '{output_dir}'")
    print(f"  源语言: {source_lang}")
    print(f"  目标语言: {target_lang}")
    print(f"  水印类型: {watermark_type}")
    print(f"  水印文字: {text_watermark}")
    print(f"  水印不透明度: {opacity}")
    print(f"  启用调整比例和边框: {'是' if enable_resize_border else '否'}")
    if enable_resize_border:
        print(f"  边框颜色: {border_color}")
        print(f"  边框百分比: {border_percentage}")
    print("=" * 60)

    # 初始化模型 (一次性加载，避免在循环中重复加载)
    print("\n正在初始化模型 (EasyOCR, Translator)，首次运行可能需要下载模型...")
    try:
        reader = easyocr.Reader(['ch_sim', 'en'])
        translator = GoogleTranslator(source=source_lang, target=target_lang)
    except Exception as e:
        print(f"模型初始化失败: {e}")
        exit()
    print("模型初始化完成，开始批量处理...\n")

    # 获取所有待处理的图片文件
    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(VALID_EXTENSIONS)]

    if not image_files:
        print(f"在 '{input_dir}' 目录中未找到任何支持的图片文件。")
        exit()

    # 遍历文件并处理 (使用tqdm显示进度条)
    for filename in tqdm(image_files, desc="批量处理进度"):
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)

        # 调用核心函数处理单张图片
        process_image_complete(input_path, output_path, reader, translator, enable_resize_border)

    print(f"\n批量处理完成！共处理 {len(image_files)} 张图片。")