# OriginInfer

轻量级深度学习推理框架，支持加载 PNNX 格式模型。

## 特性

- 支持 PNNX 模型格式解析
- 基于 Eigen 的张量运算
- 算子自动注册机制
- OpenCV 图像加载

## 已支持算子

- `nn.Conv2d`
- `nn.ReLU`
- `nn.MaxPool2d`
- `nn.Linear`
- `nn.Flatten`

## 编译

```bash
mkdir build && cd build
cmake ..
cmake --build .
```

## 运行

```bash
# 单张图片推理
./build/OriginInfer images/mnist_0_1.png

# 批量测试
./scripts/test_all_digits.sh

# PyTorch 对比验证
python3 ./scripts/verify_with_pytorch.py
```

## 目录结构

```
├── include/          # 头文件
│   ├── tensor/       # 张量类
│   ├── layer/        # 算子基类
│   └── runtime/      # 运行时
├── src/              # 源文件
│   ├── tensor/
│   ├── layer/nn/     # 各算子实现
│   └── runtime/
├── models/           # PNNX 模型
├── images/           # 测试图片
└── scripts/          # 测试脚本
```

## 依赖

- CMake >= 3.16
- Eigen3
- OpenCV
