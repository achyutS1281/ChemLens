import torch
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"Device Name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
import torch_scatter
print(f"Scatter GPU: {torch_scatter.cuda_spec}")