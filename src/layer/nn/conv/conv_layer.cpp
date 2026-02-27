#include "conv_layer.hpp"

namespace OriginInfer {

REGISTER_LAYER("nn.Conv2d", ConvLayer)

ConvLayer::ConvLayer(){
    name_ = "ConvLayer";
}

ConvLayer::~ConvLayer(){

}

void ConvLayer::Forward(const std::vector<sftensor>& inputs, std::vector<sftensor>& outputs){
    assert(inputs.size() == outputs.size() && "Conv: inputs and outputs size mismatch");

    for (size_t i = 0; i < inputs.size(); i++){
        sftensor input = inputs[i];
        sftensor output = outputs[i];  // 已由 Runtime 预分配正确大小

        int32_t in_h = input->rows();
        int32_t in_w = input->cols();
        int32_t out_h = output->rows();
        int32_t out_w = output->cols();

        // Conv2d: 6层循环（朴素实现）
        for (int32_t oc = 0; oc < out_channels_; oc++) {           // 输出通道
            for (int32_t oh = 0; oh < out_h; oh++) {               // 输出高度
                for (int32_t ow = 0; ow < out_w; ow++) {           // 输出宽度
                    float sum = 0.0f;
                    
                    for (int32_t ic = 0; ic < in_channels_; ic++) {     // 输入通道
                        for (int32_t kh = 0; kh < kernel_size_; kh++) { // 卷积核高度
                            for (int32_t kw = 0; kw < kernel_size_; kw++) { // 卷积核宽度
                                int32_t ih = oh * stride_ - padding_ + kh * dilation_;
                                int32_t iw = ow * stride_ - padding_ + kw * dilation_;
                                
                                if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
                                    // weight 布局: (out_c, in_c, kH, kW) 展平存储
                                    int32_t w_idx = oc * (in_channels_ * kernel_size_ * kernel_size_) 
                                                  + ic * (kernel_size_ * kernel_size_) 
                                                  + kh * kernel_size_ + kw;
                                    float w = weight_->data()[w_idx];
                                    sum += input->at(ic, ih, iw) * w;
                                }
                            }
                        }
                    }
                    
                    // 加 bias
                    if (bias_) {
                        sum += bias_->data()[oc];
                    }
                    output->set(oc, oh, ow, sum);
                }
            }
        }
    }
}
 
void ConvLayer::SetParams(const std::map<std::string, int32_t>& params_int, const std::map<std::string, float>& params_float){
    if (params_int.count("in_channels")) in_channels_ = params_int.at("in_channels");
    if (params_int.count("out_channels")) out_channels_ = params_int.at("out_channels");
    if (params_int.count("kernel_size")) kernel_size_ = params_int.at("kernel_size");
    if (params_int.count("stride")) stride_ = params_int.at("stride");
    if (params_int.count("padding")) padding_ = params_int.at("padding");
    if (params_int.count("dilation")) dilation_ = params_int.at("dilation");
    if (params_int.count("groups")) groups_ = params_int.at("groups");
}

void ConvLayer::LoadWeights(const std::map<std::string, sftensor>& weights) {
    weight_ = weights.at("weight");
    if (weights.count("bias")) {
        bias_ = weights.at("bias");
    } else {
        bias_ = nullptr;
    }
}


std::vector<int32_t> ConvLayer::InferOutputShape(const std::vector<std::vector<int32_t>>& input_shapes) const{
    int32_t input_height = input_shapes[0][1];
    int32_t input_width = input_shapes[0][2];

    // 完整公式，考虑 dilation
    int32_t output_height = (input_height + 2 * padding_ - dilation_ * (kernel_size_ - 1) - 1) / stride_ + 1;
    int32_t output_width = (input_width + 2 * padding_ - dilation_ * (kernel_size_ - 1) - 1) / stride_ + 1;

    return {out_channels_, output_height, output_width};
}


}