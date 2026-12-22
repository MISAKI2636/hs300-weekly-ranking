#!/bin/bash

# 赛事要求复现时不得联网，因此禁止在此写入 pip install 或 wget 等下载命令 
echo "开始执行初始化脚本..."

# 1. 为训练和测试脚本赋予可执行权限（作为双重保险，防止 Docker 环境下权限丢失）
chmod +x train.sh
chmod +x test.sh

# 2. 如果你的 Python 代码中，对临时文件夹或输出文件夹有强依赖，确保它们存在
# 规范中 temp 和 output 是外部挂载的 [cite: 30, 32]，但以防万一可以加上：
mkdir -p temp
mkdir -p output

echo "初始化完成！"