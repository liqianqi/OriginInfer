#include "linear_layer.hpp"

namespace OriginInfer {

REGISTER_LAYER("nn.Linear", LinearLayer)

LinearLayer::LinearLayer(){
    name_ = "LinearLayer";
}

LinearLayer::~LinearLayer(){

}

void LinearLayer::Forward(const std::vector<sftensor>& inputs, std::vector<sftensor>& outputs){
    assert(inputs.size() == outputs.size() && "Linear: inputs and outputs size mismatch");

    for (size_t i = 0; i < inputs.size(); i++){
        sftensor input = inputs[i];
        sftensor output = outputs[i];

        // Linear: output = input @ weight.T + bias
        // input: (in_features,)  weight: (out_features, in_features)  output: (out_features,)
        for (uint32_t o = 0; o < out_features_; o++) {
            float sum = 0.0f;
            for (uint32_t j = 0; j < in_features_; j++) {
                // weight 布局: (out_features, in_features)
                sum +=  weight_->data()[o * in_features_ + j] * input->data()[j];
            }
            output->data()[o] = sum + bias_->data()[o];
        }
    }
}

void LinearLayer::SetParams(const std::map<std::string, int32_t>& params_int, const std::map<std::string, float>& params_float){
    in_features_ = params_int.at("in_features");
    out_features_ = params_int.at("out_features");
}

void LinearLayer::LoadWeights(const std::map<std::string, sftensor>& weights){
    weight_ = weights.at("weight");
    bias_ = weights.at("bias");
}

std::vector<int32_t> LinearLayer::InferOutputShape(const std::vector<std::vector<int32_t>>& input_shapes) const{
    return {out_features_};
}

std::string LinearLayer::GetType() const {
    return "nn.Linear";
}

} // namespace OriginInfer