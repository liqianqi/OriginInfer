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

#include <vector>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdarg>
#include <cstdbool>
#include <memory>

#include <eigen3/Eigen/Core>
#include <eigen3/Eigen/Dense>
#include <eigen3/Eigen/Eigen>
#include <eigen3/unsupported/Eigen/CXX11/Tensor>

namespace OriginInfer {

template<typename T>
class Tensor {
public:
    explicit Tensor(std::shared_ptr<T> raw_ptr, uint32_t channels, uint32_t rows, uint32_t cols);

    // get the value at the given channel, row, and column
    T& at(uint32_t c, uint32_t r, uint32_t col);

    // set the value at the given channel, row, and column
    T& set(uint32_t c, uint32_t r, uint32_t col, T value);

    // get the channel at the given index
    auto slice(uint32_t c);

    // pads the tensor with the given value
    void padding(uint32_t top, uint32_t bottom, uint32_t left, uint32_t right, T value);

    // fills the tensor with the given value
    void Fill(T value);

    // fills the tensor with ones
    void Ones();

    // clones the tensor
    void Clone(const Tensor<T>& other);

    // reshapes the tensor to the given channels, rows, and columns
    void Reshape(uint32_t channels, uint32_t rows, uint32_t cols);

    // flattens the tensor to a 1D vector
    void Flatten();

    // 获取元素总数
    size_t size() const { return channels_ * rows_ * cols_; }

    // 获取各维度大小
    uint32_t channels() const { return channels_; }
    uint32_t rows() const { return rows_; }
    uint32_t cols() const { return cols_; }

    // 获取底层数据指针
    T* data() { return data_.data(); }
    const T* data() const { return data_.data(); }

    ~Tensor();

private:
    uint32_t channels_;
    uint32_t rows_;
    uint32_t cols_;

    Eigen::Tensor<T, 3, Eigen::RowMajor> data_;   
};

using ftensor = Tensor<float>;
using sftensor = std::shared_ptr<Tensor<float>>;

} 