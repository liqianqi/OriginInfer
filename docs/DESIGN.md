# OriginInfer 深度学习推理框架设计文档

基于 PNNX 模型格式，支持 YOLO、ResNet、LeNet 的轻量级推理框架。

---

## 1. PNNX 简介

PNNX (PyTorch Neural Network eXchange) 是 ncnn 团队开发的模型转换工具，能将 PyTorch 模型转换为更易解析的格式。

**转换流程**：
```
PyTorch (.pt) → TorchScript (.pt) → PNNX → .pnnx.param + .pnnx.bin
```

**优势**：
- 保留 PyTorch 原始算子语义
- 易于解析的文本格式 (.param)
- 权重二进制存储 (.bin)

---

## 2. 项目结构

```
OriginInfer/
├── include/
│   ├── tensor/
│   │   └── tensor.hpp          # 张量类（已完成）
│   ├── layer/
│   │   ├── layer.hpp           # 层基类
│   │   ├── convolution.hpp     # 卷积层
│   │   ├── batchnorm.hpp       # BatchNorm
│   │   ├── relu.hpp            # ReLU
│   │   ├── maxpool.hpp         # 最大池化
│   │   ├── avgpool.hpp         # 平均池化
│   │   ├── linear.hpp          # 全连接层
│   │   ├── flatten.hpp         # Flatten
│   │   ├── softmax.hpp         # Softmax
│   │   ├── sigmoid.hpp         # Sigmoid
│   │   ├── upsample.hpp        # 上采样（YOLO需要）
│   │   └── concat.hpp          # Concat（YOLO需要）
│   ├── parser/
│   │   └── pnnx_parser.hpp     # PNNX 模型解析器
│   ├── graph/
│   │   ├── node.hpp            # 计算图节点
│   │   └── graph.hpp           # 计算图
│   └── runtime/
│       └── runtime.hpp         # 推理运行时
├── src/
│   ├── tensor/
│   ├── layer/
│   ├── parser/
│   ├── graph/
│   └── runtime/
├── models/                     # 存放 PNNX 模型
├── tests/                      # 单元测试
└── examples/                   # 使用示例
```

---

## 3. 需要实现的算子

### 3.1 LeNet 所需算子（最简单，建议先实现）

| 算子 | 说明 |
|------|------|
| nn.Conv2d | 2D 卷积 |
| nn.ReLU | 激活函数 |
| nn.MaxPool2d | 最大池化 |
| nn.Linear | 全连接层 |
| nn.Flatten | 展平 |

### 3.2 ResNet 额外需要的算子

| 算子 | 说明 |
|------|------|
| nn.BatchNorm2d | 批归一化 |
| nn.AdaptiveAvgPool2d | 自适应平均池化 |
| pnnx.Expression | 残差连接 (add) |

### 3.3 YOLO 额外需要的算子

| 算子 | 说明 |
|------|------|
| nn.Upsample | 上采样 |
| nn.SiLU / nn.LeakyReLU | 激活函数 |
| torch.concat | 特征拼接 |
| nn.Conv2d (groups) | 分组卷积 / 深度可分离卷积 |
| pnnx.Expression | 各种表达式计算 |

### 3.4 算子优先级

```
Phase 1: LeNet
  └── Conv2d, ReLU, MaxPool2d, Linear, Flatten

Phase 2: ResNet  
  └── BatchNorm2d, AdaptiveAvgPool2d, Expression(add)

Phase 3: YOLO
  └── Upsample, SiLU, Concat, 分组卷积, 完整Expression
```

---

## 4. 核心模块设计

### 4.1 Layer 基类

```cpp
class Layer {
public:
    virtual ~Layer() = default;
    
    // 前向推理
    virtual void Forward(const std::vector<sftensor>& inputs,
                        std::vector<sftensor>& outputs) = 0;
    
    // 加载权重
    virtual void LoadWeights(const float* weights, size_t size) {}
    
    // 层名称
    virtual std::string Name() const = 0;
    
protected:
    std::string name_;
    std::map<std::string, std::any> params_;  // 层参数
};
```

### 4.2 计算图节点

```cpp
struct Node {
    std::string name;                      // 节点名
    std::string op_type;                   // 算子类型
    std::shared_ptr<Layer> layer;          // 对应的层
    std::vector<std::string> inputs;       // 输入节点名
    std::vector<std::string> outputs;      // 输出节点名
    std::map<std::string, std::any> attrs; // 属性
};
```

### 4.3 PNNX 解析器

```cpp
class PnnxParser {
public:
    // 加载模型
    bool Load(const std::string& param_path, const std::string& bin_path);
    
    // 获取计算图
    std::shared_ptr<Graph> GetGraph() const;
    
private:
    void ParseParam(const std::string& path);  // 解析 .param
    void ParseBin(const std::string& path);    // 解析 .bin
    
    std::vector<Node> nodes_;
    std::vector<float> weights_;
};
```

### 4.4 Runtime 推理引擎

```cpp
class Runtime {
public:
    // 加载模型
    bool Load(const std::string& param_path, const std::string& bin_path);
    
    // 推理
    std::vector<sftensor> Forward(const std::vector<sftensor>& inputs);
    
private:
    void BuildGraph();                         // 构建计算图
    void TopologicalSort();                    // 拓扑排序
    
    std::shared_ptr<Graph> graph_;
    std::vector<Node*> execution_order_;       // 执行顺序
};
```

---

## 5. PNNX 文件格式解析

### 5.1 .param 文件格式

```
7767517                           # 魔数
3 4                               # 节点数 边数
pnnx.Input      input.0   0 1 input.0   # 输入节点
nn.Conv2d       conv.0    1 1 input.0 conv.0 bias=1 ...  # 卷积层
pnnx.Output     output.0  1 0 conv.0    # 输出节点
```

**每行格式**：
```
算子类型  节点名  输入数  输出数  输入名...  输出名...  属性...
```

### 5.2 .bin 文件格式

二进制存储所有权重，按 float32 顺序排列。

---

## 6. 开发步骤

### Step 1: 完善 Tensor 类 ✅（已基本完成）
- [x] 基本构造/析构
- [x] 元素访问 (at, set)
- [x] 切片 (slice/chip)
- [x] 填充 (padding)
- [x] 形状变换 (reshape, flatten)
- [ ] 矩阵乘法
- [ ] 逐元素运算

### Step 2: 实现 Layer 基类
- [ ] 定义 Layer 抽象接口
- [ ] 实现层注册工厂

### Step 3: 实现基础算子（LeNet）
- [ ] Conv2d（最核心，需仔细实现）
- [ ] ReLU
- [ ] MaxPool2d
- [ ] Linear
- [ ] Flatten

### Step 4: 实现 PNNX 解析器
- [ ] 解析 .param 文件
- [ ] 解析 .bin 文件
- [ ] 构建计算图

### Step 5: 实现 Runtime
- [ ] 计算图拓扑排序
- [ ] 按序执行前向推理
- [ ] 中间结果管理

### Step 6: 测试 LeNet
- [ ] 转换 LeNet 模型
- [ ] 对比 PyTorch 输出
- [ ] 验证正确性

### Step 7: 扩展算子（ResNet）
- [ ] BatchNorm2d
- [ ] AdaptiveAvgPool2d
- [ ] Expression (add)

### Step 8: 测试 ResNet
- [ ] 转换 ResNet 模型
- [ ] 验证正确性

### Step 9: 扩展算子（YOLO）
- [ ] Upsample
- [ ] SiLU
- [ ] Concat
- [ ] 分组卷积

### Step 10: 测试 YOLO
- [ ] 转换 YOLO 模型
- [ ] 验证正确性
- [ ] 后处理（NMS）

---

## 7. 关键算子实现要点

### 7.1 Conv2d

```cpp
// 输入: (C_in, H, W)
// 权重: (C_out, C_in, kH, kW)
// 输出: (C_out, H_out, W_out)

H_out = (H + 2*padding - kH) / stride + 1
W_out = (W + 2*padding - kW) / stride + 1

// im2col + GEMM 实现（推荐）
// 1. 将输入展开成矩阵 (C_in*kH*kW, H_out*W_out)
// 2. 权重reshape成 (C_out, C_in*kH*kW)
// 3. 矩阵乘法得到输出
```

### 7.2 BatchNorm2d

```cpp
// y = (x - mean) / sqrt(var + eps) * gamma + beta
// 推理时使用 running_mean 和 running_var
```

### 7.3 MaxPool2d

```cpp
// 滑动窗口取最大值
for each output position (h, w):
    output(c, h, w) = max(input[c, h*stride:h*stride+kH, w*stride:w*stride+kW])
```

---

## 8. 测试策略

### 8.1 单元测试

每个算子单独测试：
```cpp
// 生成随机输入
// 用 PyTorch 计算参考输出
// 对比 OriginInfer 输出
// 误差 < 1e-5
```

### 8.2 集成测试

完整模型测试：
```cpp
// 加载 PNNX 模型
// 输入测试图片
// 对比 PyTorch 模型输出
```

### 8.3 模型转换命令

```bash
# 安装 pnnx
pip install pnnx

# 转换模型
pnnx model.pt inputshape=[1,3,224,224]

# 生成文件
# model.pnnx.param
# model.pnnx.bin
```

---

## 9. 参考资源

- [PNNX 项目](https://github.com/pnnx/pnnx)
- [ncnn](https://github.com/Tencent/ncnn)
- [KuiperInfer](https://github.com/zjhellofss/KuiperInfer) - 类似项目参考
- [Eigen Tensor 文档](https://eigen.tuxfamily.org/dox/unsupported/eigen_tensors.html)

---

## 10. 里程碑

| 里程碑 | 目标 | 预期产出 |
|--------|------|----------|
| M1 | LeNet 推理 | 手写数字识别 |
| M2 | ResNet 推理 | 图像分类 |
| M3 | YOLO 推理 | 目标检测 |
| M4 | 性能优化 | 多线程、SIMD |
