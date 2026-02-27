#include "runtime/runtime.hpp"
#include "layer/layer.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <regex>
#include <set>

namespace OriginInfer {

bool Runtime::Load(const std::string& param_path, const std::string& bin_path) {
    if (!ParseParam(param_path)) {
        std::cerr << "Failed to parse param file: " << param_path << std::endl;
        return false;
    }
    
    if (!ParseBin(bin_path)) {
        std::cerr << "Failed to parse bin file: " << bin_path << std::endl;
        return false;
    }
    
    BuildGraph();
    TopologicalSort();
    
    for (auto& op : execution_order_) {
        if (op->type != "pnnx.Input" && op->type != "pnnx.Output" &&
            op->type != "prim::Constant" && op->type != "Tensor.size" &&
            op->type != "prim::ListConstruct" && op->type != "Tensor.reshape") {
            op->layer = CreateLayer(op);
            if (!op->layer) {
                std::cerr << "Failed to create layer for: " << op->name 
                          << " (type: " << op->type << ")" << std::endl;
                return false;
            }
        }
    }
    
    is_loaded_ = true;
    return true;
}

static std::vector<int32_t> ParseIntTuple(const std::string& str) {
    std::vector<int32_t> result;
    std::string s = str;
    s.erase(std::remove(s.begin(), s.end(), '('), s.end());
    s.erase(std::remove(s.begin(), s.end(), ')'), s.end());
    
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            result.push_back(std::stoi(item));
        }
    }
    return result;
}

static std::vector<int32_t> ParseShape(const std::string& shape_str) {
    std::string s = shape_str;
    size_t pos = s.find(')');
    if (pos != std::string::npos) {
        s = s.substr(0, pos + 1);
    }
    return ParseIntTuple(s);
}

bool Runtime::ParseParam(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        return false;
    }
    
    std::string line;
    
    std::getline(file, line);
    int magic = std::stoi(line);
    if (magic != 7767517) {
        std::cerr << "Invalid PNNX magic number: " << magic << std::endl;
        return false;
    }
    
    std::getline(file, line);
    std::istringstream header(line);
    int num_ops, num_blobs;
    header >> num_ops >> num_blobs;
    
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        
        std::istringstream iss(line);
        std::string type, name;
        int input_count, output_count;
        
        iss >> type >> name >> input_count >> output_count;
        
        auto op = std::make_shared<RuntimeOperator>();
        op->type = type;
        op->name = name;
        
        for (int i = 0; i < input_count; ++i) {
            std::string input_name;
            iss >> input_name;
            auto operand = std::make_shared<RuntimeOperand>();
            operand->name = input_name;
            op->input_operands[input_name] = operand;
        }
        
        for (int i = 0; i < output_count; ++i) {
            std::string output_name;
            iss >> output_name;
            auto operand = std::make_shared<RuntimeOperand>();
            operand->name = output_name;
            op->output_operands[output_name] = operand;
        }
        
        std::string token;
        while (iss >> token) {
            size_t eq_pos = token.find('=');
            if (eq_pos == std::string::npos) continue;
            
            std::string key = token.substr(0, eq_pos);
            std::string value = token.substr(eq_pos + 1);
            
            if (key.empty()) continue;
            
            if (key[0] == '@') {
                std::string weight_name = key.substr(1);
                auto shape = ParseShape(value);
                op->params_int_array[weight_name + "_shape"] = shape;
            } else if (key[0] == '#') {
                std::string operand_name = key.substr(1);
                auto shape = ParseShape(value);
                if (op->input_operands.count(operand_name)) {
                    op->input_operands[operand_name]->shape = shape;
                }
                if (op->output_operands.count(operand_name)) {
                    op->output_operands[operand_name]->shape = shape;
                }
            } else if (key[0] == '$') {
                continue;
            } else {
                if (value.front() == '(') {
                    auto arr = ParseIntTuple(value);
                    op->params_int_array[key] = arr;
                } else if (value == "True" || value == "true") {
                    op->params_int["bool_" + key] = 1;
                } else if (value == "False" || value == "false") {
                    op->params_int["bool_" + key] = 0;
                } else {
                    try {
                        if (value.find('.') != std::string::npos) {
                            op->params_float[key] = std::stof(value);
                        } else {
                            op->params_int[key] = std::stoi(value);
                        }
                    } catch (...) {
                        op->params_str[key] = value;
                    }
                }
            }
        }
        
        operators_.push_back(op);
        operators_map_[op->name] = op;
        
        if (type == "pnnx.Input") {
            input_ops_.push_back(op);
        } else if (type == "pnnx.Output") {
            output_ops_.push_back(op);
        }
    }
    
    return true;
}

bool Runtime::ParseBin(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        return false;
    }
    
    std::map<std::string, std::vector<float>> weight_data;
    
    while (file.peek() != EOF) {
        uint32_t sig;
        file.read(reinterpret_cast<char*>(&sig), 4);
        if (!file || sig != 0x04034b50) {
            break;
        }
        
        uint16_t version, flags, method, mtime, mdate;
        uint32_t crc, comp_size, uncomp_size;
        uint16_t name_len, extra_len;
        
        file.read(reinterpret_cast<char*>(&version), 2);
        file.read(reinterpret_cast<char*>(&flags), 2);
        file.read(reinterpret_cast<char*>(&method), 2);
        file.read(reinterpret_cast<char*>(&mtime), 2);
        file.read(reinterpret_cast<char*>(&mdate), 2);
        file.read(reinterpret_cast<char*>(&crc), 4);
        file.read(reinterpret_cast<char*>(&comp_size), 4);
        file.read(reinterpret_cast<char*>(&uncomp_size), 4);
        file.read(reinterpret_cast<char*>(&name_len), 2);
        file.read(reinterpret_cast<char*>(&extra_len), 2);
        
        std::string filename(name_len, '\0');
        file.read(&filename[0], name_len);
        
        uint64_t real_uncomp_size = uncomp_size;
        uint64_t real_comp_size = comp_size;
        
        if (extra_len > 0) {
            std::streampos extra_start = file.tellg();
            std::streampos extra_end = extra_start + (std::streampos)extra_len;
            
            while (file.tellg() < extra_end) {
                uint16_t header_id, data_len;
                file.read(reinterpret_cast<char*>(&header_id), 2);
                file.read(reinterpret_cast<char*>(&data_len), 2);
                
                if (header_id == 0x0001) {
                    if (uncomp_size == 0xFFFFFFFF && data_len >= 8) {
                        file.read(reinterpret_cast<char*>(&real_uncomp_size), 8);
                        data_len -= 8;
                    }
                    if (comp_size == 0xFFFFFFFF && data_len >= 8) {
                        file.read(reinterpret_cast<char*>(&real_comp_size), 8);
                        data_len -= 8;
                    }
                }
                if (data_len > 0) {
                    file.seekg(data_len, std::ios::cur);
                }
            }
            file.seekg(extra_end);
        }
        
        uint64_t data_size = (method == 0) ? real_uncomp_size : real_comp_size;
        
        if (data_size == 0 || data_size > 1000000000) {
            std::cerr << "Invalid data size for " << filename << ": " << data_size << std::endl;
            continue;
        }
        
        std::vector<float> data(data_size / sizeof(float));
        file.read(reinterpret_cast<char*>(data.data()), data_size);
        
        weight_data[filename] = std::move(data);
    }
    
    for (auto& op : operators_) {
        for (auto& [key, shape] : op->params_int_array) {
            if (key.size() <= 6 || key.substr(key.size() - 6) != "_shape") {
                continue;
            }
            
            std::string wname = key.substr(0, key.size() - 6);
            std::string zip_name = op->name + "." + wname;
            
            if (!weight_data.count(zip_name)) {
                std::cerr << "Weight not found in bin: " << zip_name << std::endl;
                continue;
            }
            
            auto& data = weight_data[zip_name];
            
            uint32_t c = 1, h = 1, w = 1;
            if (shape.size() == 1) {
                w = shape[0];
            } else if (shape.size() == 2) {
                h = shape[0];
                w = shape[1];
            } else if (shape.size() == 3) {
                c = shape[0];
                h = shape[1];
                w = shape[2];
            } else if (shape.size() == 4) {
                c = shape[0] * shape[1];
                h = shape[2];
                w = shape[3];
            }
            
            auto tensor = std::make_shared<Tensor<float>>(nullptr, c, h, w);
            std::memcpy(tensor->data(), data.data(), data.size() * sizeof(float));
            
            op->weights[wname] = tensor;
        }
    }
    
    return true;
}

void Runtime::BuildGraph() {
    std::map<std::string, std::shared_ptr<RuntimeOperator>> output_to_op;
    
    for (auto& op : operators_) {
        for (auto& [name, operand] : op->output_operands) {
            output_to_op[name] = op;
        }
    }
    
    for (auto& op : operators_) {
        for (auto& [name, operand] : op->input_operands) {
            if (output_to_op.count(name)) {
                auto producer = output_to_op[name];
                op->input_operators.push_back(producer);
                producer->output_operators.push_back(op);
            }
        }
    }
}

void Runtime::TopologicalSort() {
    std::map<std::shared_ptr<RuntimeOperator>, int> in_degree;
    for (auto& op : operators_) {
        in_degree[op] = op->input_operators.size();
    }
    
    std::queue<std::shared_ptr<RuntimeOperator>> q;
    for (auto& op : operators_) {
        if (in_degree[op] == 0) {
            q.push(op);
        }
    }
    
    execution_order_.clear();
    while (!q.empty()) {
        auto op = q.front();
        q.pop();
        execution_order_.push_back(op);
        
        for (auto& next : op->output_operators) {
            if (--in_degree[next] == 0) {
                q.push(next);
            }
        }
    }
}

std::shared_ptr<Layer> Runtime::CreateLayer(const std::shared_ptr<RuntimeOperator>& op) {
    auto layer = LayerRegistry::Instance().Create(op->type);
    if (!layer) {
        return nullptr;
    }
    
    std::map<std::string, int32_t> params_int = op->params_int;
    
    if (op->params_int_array.count("kernel_size")) {
        params_int["kernel_size"] = op->params_int_array["kernel_size"][0];
    }
    if (op->params_int_array.count("stride")) {
        params_int["stride"] = op->params_int_array["stride"][0];
    }
    if (op->params_int_array.count("padding")) {
        params_int["padding"] = op->params_int_array["padding"][0];
    }
    if (op->params_int_array.count("dilation")) {
        params_int["dilation"] = op->params_int_array["dilation"][0];
    }
    
    layer->SetParams(params_int, op->params_float);
    
    std::map<std::string, sftensor> weights;
    for (auto& [name, tensor] : op->weights) {
        weights[name] = tensor;
    }
    layer->LoadWeights(weights);
    
    return layer;
}

std::vector<sftensor> Runtime::Forward(const std::vector<sftensor>& inputs) {
    if (!is_loaded_) {
        std::cerr << "Runtime not loaded" << std::endl;
        return {};
    }
    
    std::map<std::string, sftensor> tensor_map;
    
    size_t input_idx = 0;
    for (auto& op : input_ops_) {
        if (input_idx < inputs.size()) {
            for (auto& [name, operand] : op->output_operands) {
                tensor_map[name] = inputs[input_idx];
            }
            input_idx++;
        }
    }
    
    for (auto& op : execution_order_) {
        if (op->type == "pnnx.Input") {
            continue;
        }
        
        if (op->type == "pnnx.Output") {
            continue;
        }
        
        if (op->type == "prim::Constant" || op->type == "Tensor.size" || 
            op->type == "prim::ListConstruct") {
            for (auto& [name, operand] : op->output_operands) {
                tensor_map[name] = nullptr;
            }
            continue;
        }
        
        if (op->type == "Tensor.reshape") {
            sftensor input_tensor = nullptr;
            for (auto& [name, operand] : op->input_operands) {
                if (tensor_map.count(name) && tensor_map[name] != nullptr) {
                    input_tensor = tensor_map[name];
                    break;
                }
            }
            
            if (input_tensor) {
                std::vector<int32_t> new_shape;
                for (auto& [name, operand] : op->output_operands) {
                    new_shape = operand->shape;
                    break;
                }
                
                uint32_t total = input_tensor->channels() * input_tensor->rows() * input_tensor->cols();
                uint32_t c = 1, h = 1, w = total;
                
                if (new_shape.size() >= 2) {
                    w = new_shape.back();
                    h = 1;
                    c = 1;
                    if (new_shape.size() >= 3) {
                        h = new_shape[new_shape.size() - 2];
                    }
                    if (new_shape.size() >= 4) {
                        c = new_shape[new_shape.size() - 3];
                    }
                }
                
                auto output = std::make_shared<Tensor<float>>(nullptr, c, h, w);
                std::memcpy(output->data(), input_tensor->data(), total * sizeof(float));
                
                for (auto& [name, operand] : op->output_operands) {
                    tensor_map[name] = output;
                }
            }
            continue;
        }
        
        if (!op->layer) {
            std::cerr << "No layer for op: " << op->name << std::endl;
            continue;
        }
        
        std::vector<sftensor> layer_inputs;
        for (auto& [name, operand] : op->input_operands) {
            if (tensor_map.count(name) && tensor_map[name] != nullptr) {
                layer_inputs.push_back(tensor_map[name]);
            }
        }
        
        if (layer_inputs.empty()) {
            std::cerr << "No valid inputs for op: " << op->name << std::endl;
            continue;
        }
        
        std::vector<std::vector<int32_t>> input_shapes;
        for (auto& t : layer_inputs) {
            input_shapes.push_back({(int32_t)t->channels(), (int32_t)t->rows(), (int32_t)t->cols()});
        }
        
        auto out_shape = op->layer->InferOutputShape(input_shapes);
        
        std::vector<sftensor> layer_outputs;
        for (size_t i = 0; i < layer_inputs.size(); ++i) {
            uint32_t c = 1, h = 1, w = 1;
            if (out_shape.size() == 1) {
                w = out_shape[0];
            } else if (out_shape.size() == 2) {
                h = out_shape[0];
                w = out_shape[1];
            } else if (out_shape.size() >= 3) {
                c = out_shape[0];
                h = out_shape[1];
                w = out_shape[2];
            }
            layer_outputs.push_back(std::make_shared<Tensor<float>>(nullptr, c, h, w));
        }
        
        op->layer->Forward(layer_inputs, layer_outputs);
        
        size_t out_idx = 0;
        for (auto& [name, operand] : op->output_operands) {
            if (out_idx < layer_outputs.size()) {
                tensor_map[name] = layer_outputs[out_idx++];
            }
        }
    }
    
    std::vector<sftensor> outputs;
    for (auto& op : output_ops_) {
        for (auto& [name, operand] : op->input_operands) {
            if (tensor_map.count(name) && tensor_map[name] != nullptr) {
                outputs.push_back(tensor_map[name]);
            }
        }
    }
    
    return outputs;
}

std::vector<std::string> Runtime::GetInputNames() const {
    std::vector<std::string> names;
    for (auto& op : input_ops_) {
        names.push_back(op->name);
    }
    return names;
}

std::vector<std::string> Runtime::GetOutputNames() const {
    std::vector<std::string> names;
    for (auto& op : output_ops_) {
        names.push_back(op->name);
    }
    return names;
}

} // namespace OriginInfer
