import json
import glob
import os
import sys

# Import MODEL_REGISTRY to count params
from models import MODEL_REGISTRY

# To get hyperparameters, we can try to parse run_all.py manually
# Or just put defaults for now, but let's try to parse run_all.py
import re

def parse_run_all():
    exp_params = {}
    with open("run_all.py", "r") as f:
        content = f.read()
    
    # Very naive parsing: find calls to run_experiment(exp_name, model_name, ...)
    # Actually, the user passes them like:
    # "baseline_bn_v2_adam", "baseline_bn_v2", train_loader, val_loader, test_loader, device, lr=0.001, optimizer_name="adam"
    
    # It's easier to just use standard regex for the dict of kwargs
    # We will just fallback to defaults if we can't parse it easily
    pass

def count_params(model_name):
    if model_name in MODEL_REGISTRY:
        try:
            model = MODEL_REGISTRY[model_name]()
            return sum(p.numel() for p in model.parameters())
        except Exception as e:
            print("Error instantiating", model_name, e)
            return "N/A"
    return "N/A"

def main():
    print(list(MODEL_REGISTRY.keys())[:5])
    print(count_params("baseline"))
    
if __name__ == "__main__":
    main()
