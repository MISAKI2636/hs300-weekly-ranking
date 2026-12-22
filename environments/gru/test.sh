#!/bin/bash
echo "Starting testing process..."
# 将工作目录改为 /app/code
cd /app/code
# 指定执行 src 下的 python 脚本
python src/predict.py
echo "Testing process completed."