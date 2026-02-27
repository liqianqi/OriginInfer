#include "relu_layer.hpp"
#include <cstdint>

namespace OriginInfer {

REGISTER_LAYER("nn.ReLU", ReLULayer)

ReLULayer::ReLULayer(){
    name_ = "ReLULayer";
}

ReLULayer::~ReLULayer(){

}

void ReLULayer::Forward(const std::vector<sftensor>& inputs, std::vector<sftensor>& outputs){
    // 检查输入输出数量一致
    assert(inputs.size() == outputs.size() && "ReLU: inputs and outputs size mismatch");
    
    for(size_t i = 0; i < inputs.size(); i++){
        sftensor input = inputs[i];
        sftensor output = outputs[i];
        
        // 检查输入输出形状一致
        assert(input->channels() == output->channels() && 
               input->rows() == output->rows() && 
               input->cols() == output->cols() && 
               "ReLU: input and output shape mismatch");
        
        // ReLU: output = max(0, input)
        for(size_t j = 0; j < input->size(); j++){
            output->data()[j] = std::max(0.0f, input->data()[j]);
        }
    }
}

void ReLULayer::SetParams(const std::map<std::string, int32_t>& params_int, const std::map<std::string, float>& params_float)
{
    // 没有参数需要设置
}

void ReLULayer::LoadWeights(const std::map<std::string, sftensor>& weights)
{
    // 没有权重需要加载
}

std::string ReLULayer::GetType() const
{
    return name_;
}

// std::vector<int32_t> ReLULayer::InferOutputShape(const std::vector<std::vector<int32_t>>& input_shapes) const
// {
//     return input_shapes[0];
// }

} // namespace OriginInfer