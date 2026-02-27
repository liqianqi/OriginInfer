#include "tensor/tensor.hpp"
#include <cstdint>
#include <eigen3/Eigen/src/Core/util/Constants.h>
#include <eigen3/unsupported/Eigen/CXX11/src/util/CXX11Meta.h>
#include <sys/types.h>

namespace OriginInfer {

    template<typename T>
    Tensor<T>::Tensor(std::shared_ptr<T> raw_ptr, uint32_t channels, uint32_t rows, uint32_t cols)
    : channels_(channels), rows_(rows), cols_(cols), data_(channels, rows, cols) {
        data_.setZero();
        if (raw_ptr) {
            std::memcpy(data_.data(), raw_ptr.get(), channels * rows * cols * sizeof(T));
        }        
    }

    template<typename T>
    T& Tensor<T>::at(uint32_t c, uint32_t r, uint32_t col) {
        return data_(c, r, col);
    }

    template<typename T>
    T& Tensor<T>::set(uint32_t c, uint32_t r, uint32_t col, T value) {
        return data_(c, r, col) = value;
    }

    template<typename T>
    auto Tensor<T>::slice(uint32_t c) {
        return data_.chip(c, 0);
    }

    template<typename T>
    void Tensor<T>::padding(uint32_t top, uint32_t bottom, uint32_t left, uint32_t right, T value) {
        uint32_t new_rows = rows_ + top + bottom;
        uint32_t new_cols = cols_ + left + right;

        // creat eigen
        Eigen::Tensor<T, 3, Eigen::RowMajor> padding_data(channels_, new_rows, new_cols);
        padding_data.setZero();

        for (uint32_t c = 0; c < channels_; c++){
            for (uint32_t r = 0; r < rows_; r++){
                for (uint32_t col = 0; col < cols_; col++){
                    padding_data(c, r + top, col + left) = data_(c, r, col);
                }
            }
        }

        data_ = padding_data;
        rows_ = new_rows;
        cols_ = new_cols;
    }

    template<typename T>
    void Tensor<T>::Fill(T value) {
        for(uint32_t c = 0; c < channels_; c++){
            for(uint32_t r = 0; r < rows_; r++){
                for(uint32_t col = 0; col < cols_; col++){
                    data_(c, r, col) = value;
                }
            }
        }
    }

    template<typename T>
    void Tensor<T>::Ones() {
        for(uint32_t c = 0; c < channels_; c++){
            for(uint32_t r = 0; r < rows_; r++){
                for(uint32_t col = 0; col < cols_; col++){
                    data_(c, r, col) = 1;
                }
            }
        }
    }

    template<typename T>
    void Tensor<T>::Clone(const Tensor<T>& other) {
        data_ = other.data_;
        channels_ = other.channels_;
        rows_ = other.rows_;
        cols_ = other.cols_;
    }

    template<typename T>
    void Tensor<T>::Reshape(uint32_t channels, uint32_t rows, uint32_t cols) {
        // check if the new shape is valid
        if (channels * rows * cols != channels_ * rows_ * cols_) {
            throw std::invalid_argument("Tensor::Reshape: The new shape is not valid, the number of elements must be the same as the original shape!");
        }

        channels_ = channels;
        rows_ = rows;
        cols_ = cols;

        Eigen::Tensor<T, 3, Eigen::RowMajor> reshaped_data(channels_, rows_, cols_);
        std::memcpy(reshaped_data.data(), data_.data(), channels_ * rows_ * cols_ * sizeof(T));
        data_ = reshaped_data;
    }
    
    // (1, 1, channels * rows * cols)
    template<typename T>
    void Tensor<T>::Flatten() {
        Reshape(1, 1, channels_ * rows_ * cols_);
    }

    template<typename T>
    Tensor<T>::~Tensor() {
    }

// 显式实例化 float 版本
template class Tensor<float>;

}