#include "maxpool_layer.hpp"
#include <cstddef>
#include <cstdint>
#include <limits>

namespace OriginInfer {

REGISTER_LAYER("nn.MaxPool2d", MaxPoolLayer)

MaxPoolLayer::MaxPoolLayer(){
    name_ = "MaxPoolLayer";
}

MaxPoolLayer::~MaxPoolLayer() = default;

void MaxPoolLayer::SetParams(const std::map<std::string, int32_t>& params_int,
                            const std::map<std::string, float>& params_float) {
    if (params_int.count("kernel_size")) {
        kernel_size_ = params_int.at("kernel_size");
    }
    if (params_int.count("stride")) {
        stride_ = params_int.at("stride");
    }
    if (params_int.count("padding")) {
        padding_ = params_int.at("padding");
    }
}

void MaxPoolLayer::Forward(const std::vector<sftensor>& inputs, std::vector<sftensor>& outputs){
    assert(inputs.size() == outputs.size() && "MaxPool: inputs and outputs size mismatch");

    for (size_t i = 0; i < inputs.size(); i++){
        sftensor input = inputs[i];
        sftensor output = outputs[i];

        uint32_t in_h = input->rows();
        uint32_t in_w = input->cols();
        uint32_t out_h = output->rows();
        uint32_t out_w = output->cols();
        uint32_t channels = input->channels();

        // MaxPool: 滑动窗口取最大值
        for (uint32_t c = 0; c < channels; c++) {
            for (uint32_t oh = 0; oh < out_h; oh++) {
                for (uint32_t ow = 0; ow < out_w; ow++) {
                    // 计算输入窗口的起始位置
                    uint32_t h_start = oh * stride_;
                    uint32_t w_start = ow * stride_;
                    
                    // 在窗口内找最大值
                    float max_val = -std::numeric_limits<float>::max();
                    for (uint32_t kh = 0; kh < kernel_size_; kh++) {
                        for (uint32_t kw = 0; kw < kernel_size_; kw++) {
                            uint32_t h_idx = h_start + kh;
                            uint32_t w_idx = w_start + kw;
                            if (h_idx < in_h && w_idx < in_w) {
                                max_val = std::max(max_val, input->at(c, h_idx, w_idx));
                            }
                        }
                    }
                    output->set(c, oh, ow, max_val);
                }
            }
        }
    }
}

std::vector<int32_t> MaxPoolLayer::InferOutputShape(const std::vector<std::vector<int32_t>>& input_shapes) const
{
    auto& in_shape = input_shapes[0];  // {C, H, W}
    int32_t out_h = (in_shape[1] - kernel_size_) / stride_ + 1;
    int32_t out_w = (in_shape[2] - kernel_size_) / stride_ + 1;
    return {in_shape[0], out_h, out_w};  // {C, H_out, W_out}
}

} // namespace OriginInfer