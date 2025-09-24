import os
from PIL import Image, ImageDraw, ImageFont, ImageEnhance
from tqdm import tqdm

# ==============================================================================
# ---                           配置区域 (请在此修改)                          ---
# ==============================================================================

# 1. 目录设置
INPUT_DIR = 'input_images'  # 输入图片目录
OUTPUT_DIR = 'output_images'  # 输出图片目录

# 2. 水印类型: 'text' 或 'image'
WATERMARK_TYPE = 'text'

# 3. 文字水印设置 (仅当 WATERMARK_TYPE = 'text' 时有效)
TEXT_WATERMARK = "© YaoMeng"  # 水印文字
# 字体路径, Windows用户可在 C:/Windows/Fonts 找到字体。macOS在 /System/Library/Fonts
# 使用中文字体请指定中文字体文件路径，如 'simhei.ttf'
FONT_PATH = "fonts/Roboto/static/Roboto-Regular.ttf"
FONT_SIZE = 40  # 字体大小
TEXT_COLOR = (255, 255, 255)  # 水印文字颜色 (R, G, B)

# 4. 图片水印设置 (仅当 WATERMARK_TYPE = 'image' 时有效)
WATERMARK_IMAGE_PATH = 'watermark.png'  # 水印图片路径
# 水印图片缩放比例 (相对于主图的宽度)。例如 0.15 表示水印宽度为主图宽度的15%
SCALE_RATIO = 0.15

# 5. 通用设置
OPACITY = 0.5  # 水印不透明度 (0.0 完全透明 -> 1.0 完全不透明)
POSITION = 'bottom-right'  # 水印位置: 'top-left', 'top-right', 'bottom-left', 'bottom-right', 'center'
MARGIN = 20  # 水印与图片边缘的距离 (像素)

# 支持的图片文件扩展名
VALID_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')


# ==============================================================================
# ---                           核心代码 (通常无需修改)                        ---
# ==============================================================================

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


def add_watermark(image_path, output_path):
    """为单张图片添加水印"""
    try:
        # 打开主图片并转换为RGBA模式以处理透明度
        base_image = Image.open(image_path).convert("RGBA")

        # 创建一个与主图片同样大小的透明图层，用于绘制水印
        watermark_layer = Image.new("RGBA", base_image.size, (255, 255, 255, 0))

        if WATERMARK_TYPE == 'text':
            # --- 处理文字水印 ---
            font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
            draw = ImageDraw.Draw(watermark_layer)

            # 获取文字的边界框大小
            _, _, text_width, text_height = draw.textbbox((0, 0), TEXT_WATERMARK, font=font)

            # 计算位置
            pos = get_position(base_image.size, (text_width, text_height), POSITION, MARGIN)

            # 设置带透明度的颜色
            final_text_color = TEXT_COLOR + (int(255 * OPACITY),)

            # 在透明图层上绘制文字
            draw.text(pos, TEXT_WATERMARK, font=font, fill=final_text_color)

        elif WATERMARK_TYPE == 'image':
            # --- 处理图片水印 ---
            watermark_image = Image.open(WATERMARK_IMAGE_PATH).convert("RGBA")

            # 调整水印图片大小
            base_width, _ = base_image.size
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
            pos = get_position(base_image.size, watermark_image.size, POSITION, MARGIN)

            # 在透明图层上粘贴水印图片
            watermark_layer.paste(watermark_image, pos, watermark_image)

        # 将水印图层复合到主图片上
        watermarked_image = Image.alpha_composite(base_image, watermark_layer)

        # 转换为RGB模式以保存为JPG等格式
        final_image = watermarked_image.convert("RGB")

        # 保存处理后的图片
        final_image.save(output_path, quality=95)

    except FileNotFoundError as e:
        print(f"\n错误: 找不到文件 {e.filename}。请检查路径和文件名。")
    except Exception as e:
        print(f"\n处理图片 {os.path.basename(image_path)} 时发生错误: {e}")


if __name__ == "__main__":
    # 检查并创建目录
    if not os.path.isdir(INPUT_DIR):
        print(f"错误: 输入目录 '{INPUT_DIR}' 不存在。请创建并放入图片。")
        exit()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"输入目录: '{INPUT_DIR}'")
    print(f"输出目录: '{OUTPUT_DIR}'")
    print(f"水印模式: '{WATERMARK_TYPE}'")

    # 获取所有待处理的图片文件
    image_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(VALID_EXTENSIONS)]

    if not image_files:
        print(f"在 '{INPUT_DIR}' 目录中未找到任何支持的图片文件。")
        exit()

    # 遍历文件并处理 (使用tqdm显示进度条)
    for filename in tqdm(image_files, desc="添加水印进度"):
        input_path = os.path.join(INPUT_DIR, filename)
        output_path = os.path.join(OUTPUT_DIR, filename)

        # 调用核心函数处理单张图片
        add_watermark(input_path, output_path)

    print(f"\n批量添加水印完成！共处理 {len(image_files)} 张图片。")