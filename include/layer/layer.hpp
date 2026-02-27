// MIT License
// Copyright (c) 2026 
// Source URL: 
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once
#include "tensor/tensor.hpp"
#include <vector>
#include <string>
#include <memory>

namespace OriginInfer {

class Layer {
public:
    Layer() = default;
    virtual ~Layer() = default;

    // 前向推理（核心接口）
    // inputs: 输入张量列表（支持多输入，如 Concat、Add）
    // outputs: 输出张量列表（支持多输出）
    virtual void Forward(const std::vector<sftensor>& inputs,
                        std::vector<sftensor>& outputs) = 0;

    // 设置层参数（从 Operator 的 params 加载）
    virtual void SetParams(const std::map<std::string, int32_t>& params_int,
                          const std::map<std::string, float>& params_float) {}

    // 加载权重（从 Operator 的 weights 加载）
    virtual void LoadWeights(const std::map<std::string, sftensor>& weights) {}

    // 推断输出形状（用于预分配内存）
    virtual std::vector<int32_t> InferOutputShape(
        const std::vector<std::vector<int32_t>>& input_shapes) const {
        return input_shapes[0];
    }

    // 获取层类型名
    virtual std::string GetType() const = 0;

protected:
    std::string name_;
};

// Layer 工厂函数类型
using LayerCreator = std::shared_ptr<Layer>(*)();

class LayerRegistry {
public:
    static LayerRegistry& Instance(){
        static LayerRegistry instance; // 只被初始化一次
        return instance;
    }

    // 注册层, 告诉有这个类型
    void Register(const std::string& type, LayerCreator creator) {
        registry_[type] = creator;
    }

    // 创建层, 根据类型创建层
    std::shared_ptr<Layer> Create(const std::string& type) {
        auto it = registry_.find(type);
        if (it != registry_.end()) {
            return it->second();
        }
        return nullptr;
    }

private:
    LayerRegistry() = default;
    ~LayerRegistry() = default;
    LayerRegistry(const LayerRegistry&) = delete;
    LayerRegistry& operator=(const LayerRegistry&) = delete;
    LayerRegistry(LayerRegistry&&) = delete;
    LayerRegistry& operator=(LayerRegistry&&) = delete;

    std::map<std::string, LayerCreator> registry_;
};

// 注册宏（方便注册新 Layer）
#define REGISTER_LAYER(type_name, class_name) \
    static std::shared_ptr<Layer> Create##class_name() { \
        return std::make_shared<class_name>(); \
    } \
    static bool registered_##class_name = []() { \
        LayerRegistry::Instance().Register(type_name, Create##class_name); \
        return true; \
    }();

} // namespace OriginInfer