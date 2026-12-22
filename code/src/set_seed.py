"""
随机种子固定模块
确保实验的完全可复现性
"""
import os
import random
import numpy as np
import torch

def set_global_seed(seed=42):
    """
    固定所有随机源，确保完全可复现
    
    Args:
        seed: 随机种子值（默认42）
    
    说明：
        - Python内置random
        - NumPy随机数生成器
        - PyTorch CPU和CUDA随机数
        - CUDA确定性操作
    """
    # Python内置random
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch CPU
    torch.manual_seed(seed)
    
    # PyTorch CUDA
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 多GPU情况
    
    # CUDA确定性操作（可能略微降低性能，但保证可复现）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # 环境变量（影响某些底层库）
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    # PyTorch 1.8+的确定性算法（warn_only=True避免不支持的操作报错）
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except AttributeError:
        # 旧版本PyTorch不支持此API
        pass
    
    print(f"✅ 全局随机种子已固定为: {seed}")
    print(f"   - Python random: {seed}")
    print(f"   - NumPy: {seed}")
    print(f"   - PyTorch: {seed}")
    if torch.cuda.is_available():
        print(f"   - CUDA: 确定性模式已启用")

if __name__ == "__main__":
    # 测试种子固定效果
    set_global_seed(42)
    
    print("\n测试随机数生成的可复现性：")
    print(f"Python random: {random.random()}")
    print(f"NumPy random: {np.random.rand()}")
    print(f"PyTorch random: {torch.rand(1).item()}")