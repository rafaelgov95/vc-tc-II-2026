import sys
print(f"Python: {sys.executable}")
print(f"Version: {sys.version}")
try:
    import torch
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        props = torch.cuda.get_device_properties(0)
        print(f"VRAM: {props.total_mem / 1e9:.1f} GB")
except ImportError:
    print("PyTorch NOT installed")
try:
    import torchvision
    print(f"torchvision: {torchvision.__version__}")
except ImportError:
    print("torchvision NOT installed")
try:
    import matplotlib
    print(f"matplotlib: {matplotlib.__version__}")
except ImportError:
    print("matplotlib NOT installed")
try:
    import numpy
    print(f"numpy: {numpy.__version__}")
except ImportError:
    print("numpy NOT installed")
