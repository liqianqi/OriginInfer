#!/bin/bash
# 批量测试所有数字图片

cd "$(dirname "$0")/.." || exit 1

echo "========================================"
echo "  OriginInfer 批量测试 (0-9)"
echo "========================================"

correct=0
total=0

for i in 0 1 2 3 4 5 6 7 8 9; do
    img="images/mnist_${i}_1.png"
    if [ ! -f "$img" ]; then
        echo "跳过: $img (文件不存在)"
        continue
    fi
    
    result=$(./build/OriginInfer "$img" 2>&1 | grep "预测数字" | awk '{print $2}')
    
    if [ "$result" == "$i" ]; then
        status="✓"
        ((correct++))
    else
        status="✗"
    fi
    
    echo "  mnist_${i}_1.png: 期望 $i, 预测 $result  $status"
    ((total++))
done

echo "========================================"
echo "  准确率: $correct / $total"
echo "========================================"
