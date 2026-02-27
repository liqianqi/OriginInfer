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
#include "layer/layer.hpp"

namespace OriginInfer {

class MaxPoolLayer : public Layer {
public:
    MaxPoolLayer();
    ~MaxPoolLayer();

    void Forward(const std::vector<sftensor>& inputs, std::vector<sftensor>& outputs) override;

    void SetParams(const std::map<std::string, int32_t>& params_int, 
                  const std::map<std::string, float>& params_float) override;

    std::vector<int32_t> InferOutputShape(
        const std::vector<std::vector<int32_t>>& input_shapes) const override;

    std::string GetType() const override { return "nn.MaxPool2d"; }

private:
    uint32_t kernel_size_ = 2;  // 池化窗口大小
    uint32_t stride_ = 2;       // 步长
    uint32_t padding_ = 0;      // 填充
};

} // namespace OriginInfer