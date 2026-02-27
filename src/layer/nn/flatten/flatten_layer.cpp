#include "flatten_layer.hpp"

namespace OriginInfer {

FlattenLayer::FlattenLayer(){
    name_ = "FlattenLayer";
}

FlattenLayer::~FlattenLayer(){

}

void FlattenLayer::Forward(const std::vector<sftensor>& inputs, std::vector<sftensor>& outputs){
    assert(inputs.size() == outputs.size() && "Flatten: inputs and outputs size mismatch");

    for (size_t i = 0; i < inputs.size(); i++){
        sftensor input = inputs[i];
        sftensor output = outputs[i];

        // Flatten: 直接拷贝数据（output 已预分配为 1D 形状）
        assert(input->size() == output->size() && "Flatten: size mismatch");
        std::memcpy(output->data(), input->data(), input->size() * sizeof(float));
    }
}

void FlattenLayer::SetParams(const std::map<std::string, int32_t>& params_int, const std::map<std::string, float>& params_float){
    start_dim_ = params_int.at("start_dim");
    end_dim_ = params_int.at("end_dim");
}

std::vector<int32_t> FlattenLayer::InferOutputShape(const std::vector<std::vector<int32_t>>& input_shapes) const{
    return {input_shapes[0][0] * input_shapes[0][1] * input_shapes[0][2]};
}
}