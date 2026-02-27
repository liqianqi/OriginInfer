#pragma once

#include <string>
#include <vector>
#include <memory>
#include <map>
#include <queue>
#include "tensor/tensor.hpp"

namespace OriginInfer {

class Layer;
class RuntimeOperator;

// 运行时操作数（张量包装）
struct RuntimeOperand {
    std::string name;                    // 操作数名称
    std::vector<int32_t> shape;          // 形状
    std::vector<sftensor> datas;         // 实际数据（支持batch）
};

// 运行时算子节点
struct RuntimeOperator {
    std::string name;                    // 算子名称
    std::string type;                    // 算子类型 (nn.Conv2d, nn.ReLU, ...)
    
    std::shared_ptr<Layer> layer;        // 对应的层实现
    
    // 输入输出操作数
    std::map<std::string, std::shared_ptr<RuntimeOperand>> input_operands;
    std::map<std::string, std::shared_ptr<RuntimeOperand>> output_operands;
    
    // 拓扑关系
    std::vector<std::shared_ptr<RuntimeOperator>> input_operators;   // 前驱节点
    std::vector<std::shared_ptr<RuntimeOperator>> output_operators;  // 后继节点
    
    // 算子属性参数
    std::map<std::string, int32_t> params_int;
    std::map<std::string, float> params_float;
    std::map<std::string, std::string> params_str;
    std::map<std::string, std::vector<int32_t>> params_int_array;
    std::map<std::string, std::vector<float>> params_float_array;
    
    // 算子权重
    std::map<std::string, std::shared_ptr<Tensor<float>>> weights;
};

// 推理运行时
class Runtime {
public:
    Runtime() = default;
    ~Runtime() = default;

    // 从 PNNX 文件加载模型
    // param_path: .pnnx.param 文件路径
    // bin_path: .pnnx.bin 文件路径
    bool Load(const std::string& param_path, const std::string& bin_path);

    // 前向推理
    // inputs: 输入张量列表
    // 返回: 输出张量列表
    std::vector<sftensor> Forward(const std::vector<sftensor>& inputs);

    // 获取输入节点名
    std::vector<std::string> GetInputNames() const;

    // 获取输出节点名
    std::vector<std::string> GetOutputNames() const;

    // 获取所有算子
    const std::vector<std::shared_ptr<RuntimeOperator>>& GetOperators() const {
        return operators_;
    }

private:
    // 解析 .param 文件
    bool ParseParam(const std::string& path);

    // 解析 .bin 文件（加载权重）
    bool ParseBin(const std::string& path);

    // 构建计算图（连接算子间的拓扑关系）
    void BuildGraph();

    // 拓扑排序（确定执行顺序）
    void TopologicalSort();

    // 根据算子类型创建对应的 Layer
    std::shared_ptr<Layer> CreateLayer(const std::shared_ptr<RuntimeOperator>& op);

    // 为算子创建输出张量
    void AllocateOutputTensors(const std::shared_ptr<RuntimeOperator>& op);

    // 探测单个算子的输出形状
    std::vector<int32_t> InferOutputShape(const std::shared_ptr<RuntimeOperator>& op);

private:
    std::vector<std::shared_ptr<RuntimeOperator>> operators_;       // 所有算子
    std::vector<std::shared_ptr<RuntimeOperator>> execution_order_; // 执行顺序
    
    std::vector<std::shared_ptr<RuntimeOperator>> input_ops_;       // 输入节点
    std::vector<std::shared_ptr<RuntimeOperator>> output_ops_;      // 输出节点
    
    std::map<std::string, std::shared_ptr<RuntimeOperator>> operators_map_; // 名称->算子映射
    
    bool is_loaded_ = false;
};

} // namespace OriginInfer
