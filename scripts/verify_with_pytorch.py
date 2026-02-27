#!/usr/bin/env python3
"""
使用 PyTorch 验证模型预测结果
用于对比 OriginInfer 推理框架的正确性
"""

import torch
from PIL import Image
import numpy as np
import os

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    
    model_path = os.path.join(project_dir, 'models/lenet_mnist_model_scripted.pt')
    images_dir = os.path.join(project_dir, 'images')
    
    print("========================================")
    print("  PyTorch LeNet 验证测试")
    print("========================================")
    print(f"  模型: {model_path}")
    print()
    
    model = torch.jit.load(model_path)
    model.eval()
    
    mean = 0.1307
    std = 0.3081
    
    correct = 0
    total = 0
    
    for i in range(10):
        img_path = os.path.join(images_dir, f'mnist_{i}_1.png')
        if not os.path.exists(img_path):
            print(f"  跳过: mnist_{i}_1.png (文件不存在)")
            continue
        
        img = Image.open(img_path).convert('L')
        img_np = np.array(img, dtype=np.float32) / 255.0
        img_np = (img_np - mean) / std
        
        x = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0)
        
        with torch.no_grad():
            output = model(x)
            pred = output.argmax(dim=1).item()
        
        status = '✓' if pred == i else '✗'
        if pred == i:
            correct += 1
        total += 1
        
        print(f"  mnist_{i}_1.png: 期望 {i}, 预测 {pred}  {status}")
    
    print()
    print("========================================")
    print(f"  准确率: {correct} / {total}")
    print("========================================")

if __name__ == '__main__':
    main()
