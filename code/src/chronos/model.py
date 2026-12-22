# code/model.py
import torch
from chronos import ChronosPipeline

def get_chronos_model(model_size="small"):
    """
    加载 Chronos 预训练基础模型。
    4060 (8G 显存) 推荐使用 'small' (46M) 或 'base' (200M)。
    使用 bfloat16 精度可以大幅节省显存并加快推理速度。
    """
    model_id = f"amazon/chronos-t5-{model_size}"
    print(f"[*] 正在加载 {model_id} 模型到 GPU...")
    
    pipeline = ChronosPipeline.from_pretrained(
        model_id,
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        torch_dtype=torch.bfloat16,
    )
    return pipeline