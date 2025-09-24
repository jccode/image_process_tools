import os
from PIL import Image


def pad_to_3x4_fixed_width(input_folder, output_folder, background_color='white'):
    """
    批量处理图片：保持原始宽度不变，通过填充上下背景的方式将宽高比调整为 3:4。
    如果图片本身已经比 3:4 更高，则会跳过该图片。

    :param input_folder: 输入图片文件夹路径
    :param output_folder: 输出图片文件夹路径
    :param background_color: 填充的背景色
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

                # 3. 创建一个新的背景画布（宽度不变，高度为计算出的目标高度）
                #    处理带透明度的PNG图片
                if img.mode == 'RGBA':
                    background = Image.new('RGBA', (original_width, target_height), background_color)
                else:
                    img = img.convert('RGB')  # 确保为RGB模式
                    background = Image.new('RGB', (original_width, target_height), background_color)

                # 4. 计算粘贴位置（水平居中，垂直居中）
                #    因为宽度相同，所以 x 坐标是 0
                paste_x = 0
                paste_y = (target_height - original_height) // 2

                # 5. 将原图粘贴到新画布的中央
                background.paste(img, (paste_x, paste_y))

                # 6. 保存处理后的图片
                output_path = os.path.join(output_folder, filename)
                # 为了最好的兼容性，如果原图是PNG，可以考虑保存为PNG或指定JPG的质量
                if filename.lower().endswith('.png'):
                    background.save(output_path, 'PNG')
                else:
                    background.save(output_path, 'JPEG', quality=95)

                print(f"成功处理: '{filename}' -> 新尺寸 ({original_width}x{target_height})")

        except Exception as e:
            print(f"处理失败 '{filename}': {e}")


# --- 如何使用 ---
if __name__ == "__main__":
    input_dir = "input_images"  # 存放原始图片的文件夹
    output_dir = "output_images_3x4"  # 存放结果的文件夹

    # 你可以在这里自定义背景颜色，例如 'black', 'white', '#f0f0f0' (浅灰)
    bg_color = 'white'

    pad_to_3x4_fixed_width(input_dir, output_dir, background_color=bg_color)
    print("\n处理完成！")