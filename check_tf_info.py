#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""TensorFlow信息检查脚本"""

import tensorflow as tf
import sys
import os

print("=" * 60)
print("TensorFlow Information")
print("=" * 60)
print()

# 基本信息
print("1. Basic Information:")
print(f"   TensorFlow Version: {tf.__version__}")
print(f"   Python Version: {sys.version.split()[0]}")
print(f"   Installation Path: {tf.__file__}")
print()

# 列出所有可用设备
print("2. Available Devices:")
devices = tf.config.list_physical_devices()
for device in devices:
    print(f"   - {device}")
print()

# 检查GPU支持
print("3. GPU Support:")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"   GPU Device Count: {len(gpus)}")
    for i, gpu in enumerate(gpus):
        print(f"   GPU {i}: {gpu}")
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
            print(f"      Memory Growth: Enabled")
        except RuntimeError as e:
            print(f"      Error: {e}")
else:
    print("   No GPU devices detected (using CPU version)")
print()

# TensorFlow构建信息
print("4. TensorFlow Build Information:")
try:
    print(f"   Built with CUDA: {tf.test.is_built_with_cuda()}")
    print(f"   GPU Available: {tf.test.is_gpu_available()}")
except Exception as e:
    print(f"   Could not check GPU info: {e}")
print()

# 测试简单计算
print("5. Test Computation:")
try:
    a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    b = tf.constant([[1.0, 1.0], [0.0, 1.0]])
    c = tf.matmul(a, b)
    print("   Matrix multiplication test: SUCCESS")
    print(f"   Result:\n{c.numpy()}")
except Exception as e:
    print(f"   Test failed: {e}")
print()

# 环境信息
print("6. Environment Information:")
print(f"   Conda Environment: {os.environ.get('CONDA_DEFAULT_ENV', 'Not in conda')}")
print(f"   Python Executable: {sys.executable}")
print()

print("=" * 60)
print("Check Complete")
print("=" * 60)























