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
#include "tensor/tensor.hpp"

namespace OriginInfer {

class ConvLayer : public Layer {
public:
    ConvLayer();
    ~ConvLayer();

    void Forward(const std::vector<sftensor>& inputs, std::vector<sftensor>& outputs) override;

    void SetParams(const std::map<std::string, int32_t>& params_int, const std::map<std::string, float>& params_float) override;

    std::vector<int32_t> InferOutputShape(const std::vector<std::vector<int32_t>>& input_shapes) const override;

    std::string GetType() const override { return "nn.Conv2d"; }

    void LoadWeights(const std::map<std::string, sftensor>& weights) override;

private:
    int32_t in_channels_ = 0;
    int32_t out_channels_ = 0;
    int32_t kernel_size_ = 0;
    int32_t stride_ = 1;
    int32_t padding_ = 0;
    int32_t dilation_ = 1;
    int32_t groups_ = 1;
    sftensor weight_;
    sftensor bias_;
};

}