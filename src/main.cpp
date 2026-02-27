#include "runtime/runtime.hpp"
#include "tensor/tensor.hpp"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <iomanip>

using namespace OriginInfer;

sftensor LoadMNISTImage(const std::string& path) {
    cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
    
    if (img.empty()) {
        std::cerr << "Failed to load image: " << path << std::endl;
        return nullptr;
    }
    
    if (img.cols != 28 || img.rows != 28) {
        cv::resize(img, img, cv::Size(28, 28));
    }
    
    auto tensor = std::make_shared<Tensor<float>>(nullptr, 1, 28, 28);
    
    const float mean = 0.1307f;
    const float std_dev = 0.3081f;
    
    for (int h = 0; h < 28; ++h) {
        for (int w = 0; w < 28; ++w) {
            float pixel = static_cast<float>(img.at<uchar>(h, w)) / 255.0f;
            pixel = (pixel - mean) / std_dev;
            tensor->at(0, h, w) = pixel;
        }
    }
    
    return tensor;
}

int ArgMax(const sftensor& tensor) {
    if (!tensor) return -1;
    
    int size = tensor->size();
    if (size == 0) return -1;
    
    int max_idx = 0;
    float max_val = tensor->data()[0];
    
    for (int i = 1; i < size; ++i) {
        if (tensor->data()[i] > max_val) {
            max_val = tensor->data()[i];
            max_idx = i;
        }
    }
    
    return max_idx;
}

void PrintProbabilities(const sftensor& output) {
    if (!output) return;
    
    float* data = output->data();
    int size = output->size();
    
    float max_val = *std::max_element(data, data + size);
    float sum = 0.0f;
    std::vector<float> probs(size);
    for (int i = 0; i < size; ++i) {
        probs[i] = std::exp(data[i] - max_val);
        sum += probs[i];
    }
    if (sum > 0) {
        for (int i = 0; i < size; ++i) {
            probs[i] /= sum;
        }
    }
    
    std::cout << "\n概率分布:" << std::endl;
    for (int i = 0; i < size; ++i) {
        int bar_len = static_cast<int>(probs[i] * 50);
        std::cout << "  " << i << " [";
        for (int j = 0; j < bar_len; ++j) std::cout << "=";
        for (int j = bar_len; j < 50; ++j) std::cout << " ";
        std::cout << "] " << std::fixed << std::setprecision(2) << probs[i] * 100.0f << "%" << std::endl;
    }
}

int main(int argc, char* argv[]) {
    // 层注册由 REGISTER_LAYER 宏自动完成（需要 whole-archive 链接）
    
    std::string param_path = "models/lenet_from_state_traced.pnnx.param";
    std::string bin_path = "models/lenet_from_state_traced.pnnx.bin";
    std::string image_path = "images/mnist_0_1.png";
    
    if (argc >= 2) {
        image_path = argv[1];
    }
    if (argc >= 3) {
        param_path = argv[2];
    }
    if (argc >= 4) {
        bin_path = argv[3];
    }
    
    std::cout << "========================================" << std::endl;
    std::cout << "  OriginInfer - LeNet MNIST 推理测试" << std::endl;
    std::cout << "========================================" << std::endl;
    
    std::cout << "\n[1] 加载模型..." << std::endl;
    std::cout << "    param: " << param_path << std::endl;
    std::cout << "    bin:   " << bin_path << std::endl;
    
    Runtime runtime;
    if (!runtime.Load(param_path, bin_path)) {
        std::cerr << "Failed to load model!" << std::endl;
        return 1;
    }
    std::cout << "    模型加载成功!" << std::endl;
    
    std::cout << "\n[2] 加载测试图片..." << std::endl;
    std::cout << "    image: " << image_path << std::endl;
    
    auto input = LoadMNISTImage(image_path);
    if (!input) {
        std::cerr << "Failed to load image!" << std::endl;
        return 1;
    }
    std::cout << "    图片加载成功! shape: [1, " << input->channels() << ", " 
              << input->rows() << ", " << input->cols() << "]" << std::endl;
    
    std::cout << "\n[3] 执行推理..." << std::endl;
    auto outputs = runtime.Forward({input});
    
    if (outputs.empty()) {
        std::cerr << "Inference failed!" << std::endl;
        return 1;
    }
    
    auto output = outputs[0];
    std::cout << "    推理完成! output shape: [1, " << output->channels() << ", " 
              << output->rows() << ", " << output->cols() << "]" << std::endl;
    
    std::cout << "\n[4] 预测结果" << std::endl;
    int predicted = ArgMax(output);
    std::cout << "    预测数字: " << predicted << std::endl;
    
    PrintProbabilities(output);
    
    std::cout << "\n========================================" << std::endl;
    
    return 0;
}
