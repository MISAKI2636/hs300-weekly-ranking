#!/bin/bash
# 环境初始化操作，由于依赖已经在 Dockerfile 中装好，这里可以保留为空或进行文件目录预检
echo "Initialization started..."
mkdir -p /app/model /app/output /app/temp
echo "Initialization finished."