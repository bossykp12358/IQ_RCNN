#!/bin/bash
# TensorFlow信息检查脚本

echo "=========================================="
echo "TensorFlow 信息检查"
echo "=========================================="
echo ""

# 检查Python版本
echo "1. Python版本:"
python --version
echo ""

# 检查TensorFlow是否安装
echo "2. 检查TensorFlow安装:"
python -c "import tensorflow as tf; print('TensorFlow版本:', tf.__version__)" 2>&1 | grep -v "WARNING" | grep -v "UserWarning" | grep -v "oneDNN"
echo ""

# 获取TensorFlow详细信息
echo "3. TensorFlow详细信息:"
python << EOF
import tensorflow as tf
import sys
import os

print("TensorFlow版本:", tf.__version__)
print("TensorFlow安装路径:", tf.__file__)
print("Python版本:", sys.version.split()[0])
print("")

# 列出所有可用设备
print("可用设备:")
devices = tf.config.list_physical_devices()
for device in devices:
    print("  -", device)
print("")

# 检查GPU支持
print("GPU支持:")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print("  GPU设备数量:", len(gpus))
    for i, gpu in enumerate(gpus):
        print(f"  GPU {i}: {gpu}")
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
            print(f"    内存增长: 已启用")
        except RuntimeError as e:
            print(f"    错误: {e}")
else:
    print("  未检测到GPU设备（使用CPU版本）")
print("")

# TensorFlow构建信息
print("TensorFlow构建信息:")
print("  CUDA支持:", tf.test.is_built_with_cuda())
print("  GPU可用:", tf.test.is_gpu_available())
print("")

# 测试简单计算
print("4. 测试TensorFlow计算:")
try:
    a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    b = tf.constant([[1.0, 1.0], [0.0, 1.0]])
    c = tf.matmul(a, b)
    print("  矩阵乘法测试成功")
    print("  结果:", c.numpy())
except Exception as e:
    print("  测试失败:", str(e))
print("")

echo "=========================================="
echo "检查完成"
echo "=========================================="

EOF























