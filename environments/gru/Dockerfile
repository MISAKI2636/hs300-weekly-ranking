# 使用包含 PyTorch 和 CUDA 环境的基础镜像
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

# 设置容器内的根工作目录为 app [cite: 19]
WORKDIR /app

# 将当前目录下的所有文件拷贝到容器的 /app 中
COPY . /app

# 使用 uv 工具加速安装依赖包，确保在断网前完成环境构建 
RUN pip install uv && \
    uv pip install --system -r /app/requirements.txt

# 赋予 shell 脚本执行权限
RUN chmod +x /app/init.sh /app/train.sh /app/test.sh