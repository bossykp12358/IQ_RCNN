#!/bin/bash
# TensorFlow安装脚本

echo "正在安装TensorFlow..."

# 取消代理设置（如果需要）
unset HTTP_PROXY
unset HTTPS_PROXY
unset http_proxy
unset https_proxy

# 方法1: 使用默认源安装
echo "尝试使用默认源安装..."
pip install tensorflow

# 如果方法1失败，尝试使用国内镜像源
if [ $? -ne 0 ]; then
    echo "默认源安装失败，尝试使用清华镜像源..."
    pip install tensorflow -i https://pypi.tuna.tsinghua.edu.cn/simple
fi

# 如果还是失败，尝试使用阿里云镜像
if [ $? -ne 0 ]; then
    echo "清华镜像源失败，尝试使用阿里云镜像源..."
    pip install tensorflow -i https://mirrors.aliyun.com/pypi/simple/
fi

# 验证安装
echo "验证TensorFlow安装..."
python -c "import tensorflow as tf; print('TensorFlow版本:', tf.__version__)"

echo "安装完成！"

