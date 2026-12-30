"""CPU tensor/mask invariance check. No training, prices or saved weights."""
import sys
from pathlib import Path
import numpy as np  # Load NumPy before torch on Conda/Windows to avoid duplicate OpenMP initialization.
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/src'))
from config import config
from model import StockTransformer
torch.set_num_threads(2)
torch.manual_seed(42)
model=StockTransformer(input_dim=8,config=config,num_stocks=4).eval()
ids=torch.tensor([[0,1,2,-1],[3,1,-1,-1]])
x=torch.randn(2,4,config['sequence_length'],8)
with torch.inference_mode():
    before=model(x,ids,return_dict=True)
    x[ids<0]=100
    after=model(x,ids,return_dict=True)
for head in ('rank','return','top'):
    assert before[head].shape==ids.shape
    assert torch.isfinite(before[head][ids>=0]).all()
    torch.testing.assert_close(before[head][ids>=0],after[head][ids>=0])
    print(head,tuple(before[head].shape),'finite; padding invariance PASS')
