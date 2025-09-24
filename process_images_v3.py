import os
from PIL import Image, ImageDraw


def get_average_corner_color(image, sample_size=10):
    """
    通过对图像四个角落的像素进行采样，计算并返回平均颜色。

    :param image: PIL Image 对象
    :param sample_size: 每个角落采样的像素区域边长
    :return: (R, G, B) 元组或 (R, G, B, A) 元组
    """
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


def process_image_to_3x4(input_folder, output_folder, border_color='yellow',
                         border_percentage=0.05):
    """
    批量处理图片：
    - 如果原始比例小于 3:4 (图片较宽)，则保持宽度不变，通过填充上下背景达到 3:4。
    - 如果原始比例大于或等于 3:4 (图片较窄或相同)，则保持宽度不变，通过裁剪上下部分达到 3:4。
    - 最终为图片增加一个黄色边框。

    :param input_folder: 输入图片文件夹路径
    :param output_folder: 输出图片文件夹路径
    :param border_color: 边框颜色
    :param border_percentage: 边框粗细占图片宽度的百分比 (例如 0.05 代表 5%)
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for filename in os.listdir(input_folder):
        input_path = os.path.join(input_folder, filename)
        if not os.path.isfile(input_path):
            continue

        try:
            with Image.open(input_path) as img:
                original_width, original_height = img.size
                target_ratio = 3 / 4  # 宽:高

                # 1. 计算目标高度，以原始宽度为基准
                #    目标高度 = 原始宽度 / 目标宽高比 = 原始宽度 * (1 / 目标宽高比) = 原始宽度 * (高/宽)
                #    所以，目标高度 = original_width * (4 / 3)
                target_height = int(round(original_width * 4 / 3))

                processed_img = None  # 用于存储裁剪或填充后的图片

                # --- 裁剪或填充逻辑 ---
                if original_height < target_height:
                    # 图片比较“宽”，需要填充上下
                    print(f"处理 '{filename}': 原始比例 {original_width}:{original_height} (比3:4宽)，进行填充...")

                    # 自动识别背景色
                    if img.mode == 'RGBA':
                        # 如果是RGBA模式，先转为RGB进行颜色识别，再转回RGBA
                        temp_img_rgb = img.convert('RGB')
                        background_color = get_average_corner_color(temp_img_rgb)
                        # 重新创建 RGBA 格式的颜色
                        # background_color_rgba = background_color + (255,)
                        # background = Image.new('RGBA', (original_width, target_height), background_color_rgba)
                    else:
                        img = img.convert('RGB')
                        background_color = get_average_corner_color(img)
                        # background = Image.new('RGB', (original_width, target_height), background_color)

                    # 创建新的背景画布
                    if img.mode == 'RGBA':
                        processed_img = Image.new('RGBA', (original_width, target_height), background_color)
                        img_to_paste = img
                    else:
                        img_to_paste = img.convert('RGB')
                        processed_img = Image.new('RGB', (original_width, target_height), background_color)

                    # 计算粘贴位置（水平居中，垂直居中）
                    paste_x = 0
                    paste_y = (target_height - original_height) // 2
                    processed_img.paste(img_to_paste, (paste_x, paste_y))

                else:
                    # 图片比较“高”或正好是 3:4，需要裁剪上下
                    print(f"处理 '{filename}': 原始比例 {original_width}:{original_height} (比3:4高或相等)，进行裁剪...")

                    # 计算裁剪区域
                    crop_left = 0
                    crop_right = original_width

                    # 裁剪高度为 target_height
                    crop_top = (original_height - target_height) // 2
                    crop_bottom = crop_top + target_height

                    processed_img = img.crop((crop_left, crop_top, crop_right, crop_bottom))

                # --- 添加黄色边框 ---
                if processed_img:
                    # 将处理后的图片转换为 RGB 模式，以便添加边框（RGBA模式的边框绘制可能不一致）
                    if processed_img.mode != 'RGB':
                        processed_img = processed_img.convert('RGB')

                    border_size = int(round(original_width * border_percentage))
                    if border_size < 1:  # 确保边框至少有1像素
                        border_size = 1

                    # 创建一个更大的画布来放置带边框的图片
                    final_width = processed_img.width + 2 * border_size
                    final_height = processed_img.height + 2 * border_size

                    final_img = Image.new('RGB', (final_width, final_height), border_color)

                    # 将处理后的图片粘贴到新画布的中央
                    final_img.paste(processed_img, (border_size, border_size))

                    # 保存最终图片
                    output_path = os.path.join(output_folder, filename)
                    # 根据原文件类型保存，或者统一保存为JPEG
                    if filename.lower().endswith('.png'):
                        final_img.save(output_path, 'PNG')
                    else:
                        final_img.save(output_path, 'JPEG', quality=90)  # 适当降低质量以控制文件大小

                    print(f"完成 '{filename}' -> 最终尺寸 ({final_width}x{final_height})，含 {border_size}px 边框。")
                else:
                    print(f"警告: '{filename}' 未能生成处理后的图片。")

        except Exception as e:
            print(f"处理失败 '{filename}': {e}")


def pad_to_3x4_fixed_width(input_folder, output_folder):
    """
    批量处理图片：保持原始宽度不变，通过填充上下背景的方式将宽高比调整为 3:4。
    填充的背景色会根据原图的四个角落自动识别。

    :param input_folder: 输入图片文件夹路径
    :param output_folder: 输出图片文件夹路径
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for filename in os.listdir(input_folder):
        input_path = os.path.join(input_folder, filename)
        if not os.path.isfile(input_path):
            continue

        try:
            with Image.open(input_path) as img:
                original_width, original_height = img.size

                # 1. 根据原始宽度计算目标高度
                target_height = int(round(original_width * 4 / 3))

                # 2. 检查：如果目标高度小于原始高度，说明原图更“高”，则跳过
                if target_height < original_height:
                    print(
                        f"跳过: '{filename}' 的原始比例 ({original_width}:{original_height}) 已经比 3:4 更高，无需处理。")
                    continue

                # 3. 自动识别背景色
                if img.mode == 'RGBA':
                    # 如果是RGBA模式，先转为RGB进行颜色识别，再转回RGBA
                    temp_img_rgb = img.convert('RGB')
                    background_color = get_average_corner_color(temp_img_rgb)
                    # 重新创建 RGBA 格式的颜色
                    background_color_rgba = background_color + (255,)
                    background = Image.new('RGBA', (original_width, target_height), background_color_rgba)
                else:
                    img = img.convert('RGB')
                    background_color = get_average_corner_color(img)
                    background = Image.new('RGB', (original_width, target_height), background_color)

                # 4. 计算粘贴位置（水平居中，垂直居中）
                paste_x = 0
                paste_y = (target_height - original_height) // 2

                # 5. 将原图粘贴到新画布的中央
                background.paste(img, (paste_x, paste_y))

                # 6. 保存处理后的图片
                output_path = os.path.join(output_folder, filename)
                if filename.lower().endswith('.png'):
                    background.save(output_path, 'PNG')
                else:
                    background.save(output_path, 'JPEG', quality=95)

                print(f"成功处理: '{filename}' -> 新尺寸 ({original_width}x{target_height})")

        except Exception as e:
            print(f"处理失败 '{filename}': {e}")


# --- 如何使用 ---
if __name__ == "__main__":
    input_dir = "input_images"
    output_dir = "output_images_3x4_auto_bg"

    #pad_to_3x4_fixed_width(input_dir, output_dir)
    # 自定义参数
    frame_color = 'yellow'  # 边框颜色
    frame_percentage = 0.02  # 边框大小占图片宽度的百分比 (这里是2%)

    process_image_to_3x4(input_dir, output_dir,
                         border_color=frame_color,
                         border_percentage=frame_percentage)
    print("\n处理完成！")