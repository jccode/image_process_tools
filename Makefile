# Makefile for packaging the image processing tools

# 打包输出文件名
PACKAGE_NAME := image_processing_tools
PACKAGE_DIR := dist/$(PACKAGE_NAME)
ZIP_FILE := $(PACKAGE_NAME).zip

# 需要包含的文件类型
PYTHON_FILES := $(wildcard *.py)
REQUIREMENTS_FILE := requirements.txt
FONTS_DIR := fonts

# 排除的目录
EXCLUDE_DIRS := .git .idea .venv output_*

# 默认目标
all: clean package

# 准备打包目录
prepare:
	@echo "准备打包目录..."
	@mkdir -p $(PACKAGE_DIR)
	@mkdir -p $(PACKAGE_DIR)/$(FONTS_DIR)
	@mkdir -p $(PACKAGE_DIR)/input_images
	@echo "\n" > $(PACKAGE_DIR)/input_images/.gitkeep  # 创建空文件以确保目录存在

# 复制文件到打包目录
copy_files:
	@echo "复制文件到打包目录..."
	@cp $(PYTHON_FILES) $(PACKAGE_DIR)/
	@cp $(REQUIREMENTS_FILE) $(PACKAGE_DIR)/
	@cp -r $(FONTS_DIR)/* $(PACKAGE_DIR)/$(FONTS_DIR)/
	@cp .gitignore $(PACKAGE_DIR)/

# 创建zip包
package: prepare copy_files
	@echo "创建打包文件 $(ZIP_FILE)..."
	@# 先创建完整的zip包
	@cd $(PACKAGE_DIR) && zip -r ../$(ZIP_FILE) .
	@# 排除input_images目录中的文件但保留目录
	@zip -d $(ZIP_FILE) "$(PACKAGE_NAME)/input_images/*" || true
	@# 排除所有output开头的目录
	@zip -d $(ZIP_FILE) "$(PACKAGE_NAME)/output_*" || true
	@echo "打包完成！"

# 清理临时文件
clean:
	@echo "清理临时文件..."
	@rm -rf $(PACKAGE_DIR) $(ZIP_FILE)
	@echo "清理完成！"

# 安装依赖
install:
	@echo "安装依赖..."
	@pip install -r $(REQUIREMENTS_FILE)
	@echo "依赖安装完成！"

# 运行整合后的程序
run:
	@python combined_image_processor.py

# 帮助信息
help:
	@echo "可用的命令："
	@echo "  make            - 清理并创建打包文件"
	@echo "  make package    - 创建打包文件（不清理）"
	@echo "  make clean      - 清理临时文件"
	@echo "  make install    - 安装依赖"
	@echo "  make run        - 运行整合后的程序"
	@echo "  make help       - 显示此帮助信息"

.PHONY: all prepare copy_files package clean install run help