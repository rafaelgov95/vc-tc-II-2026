import os
import glob
import json
import re
import torch

def get_all_models_registry():
    # Lemos models.py como texto
    with open("models.py", "r", encoding="utf-8") as f:
        code = f.read()
    
    # Descomentamos tudo dentro do MODEL_REGISTRY
    # Encontra o bloco
    import ast
    
    # Truque simples: vamos apenas dar import models e forçar a adição de todas as classes
    # Mas como estão comentadas, vamos usar regex para pegar o nome da classe
    # Ex: # "baseline": BaselineCNN_v1,
    pattern = re.compile(r'#?\s*"([^"]+)"\s*:\s*([A-Za-z0-9_]+)\s*,?')
    matches = pattern.findall(code)
    
    # Vamos importar o módulo models
    import sys
    import models
    
    registry = {}
    for model_name, class_name in matches:
        if hasattr(models, class_name):
            registry[model_name] = getattr(models, class_name)
            
    return registry

def get_params_count(registry, model_name):
    if model_name in registry:
        try:
            model = registry[model_name]()
            return sum(p.numel() for p in model.parameters())
        except Exception:
            return "N/A"
    return "N/A"

def patch_advanced():
    registry = get_all_models_registry()
    
    files = glob.glob("results/summary_*.json")
    patched = 0
    
    for f in files:
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)
            
        exp_name = data.get("exp_name", os.path.basename(f).replace("summary_", "").replace(".json", ""))
        
        # 1. Ajuste de chaves antigas para o padrão novo
        if "experiment" in data:
            data["exp_name"] = data.pop("experiment")
            
        if "test_accuracy" in data:
            data["global_accuracy"] = data.pop("test_accuracy")
            
        # 2. Ajuste do formato de best_class e worst_class (de Lista para Dict)
        for key in ["best_class", "worst_class"]:
            if key in data and isinstance(data[key], list):
                if len(data[key]) >= 3:
                    # Formato antigo: [idx, "nome", score]
                    data[key] = {
                        "name": data[key][1],
                        "score": data[key][2]
                    }
                    
        # 3. Adicionar Tempo (zerado se não existir)
        if "time_seconds" not in data:
            data["time_seconds"] = 0.0
            
        # 4. Inferir hiperparâmetros básicos
        params = data.get("parameters", {})
        
        # Tentativa de associar o model_name a partir do exp_name
        model_name = "N/A"
        for m in registry.keys():
            if m in exp_name:
                model_name = m
                break
                
        if exp_name == "v7_pyramid_clahe_swa":
            model_name = "v7_pyramid_clahe"
            
        params["model_name"] = params.get("model_name", model_name)
        params["params_count"] = get_params_count(registry, params["model_name"])
        
        # Inserir valores padrão para hiperpâmetros faltantes caso o script não os tenha
        if "lr" not in params:
            if "sgd" in exp_name:
                params["lr"] = 0.01
                params["optimizer"] = "sgd"
            else:
                params["lr"] = 0.001
                params["optimizer"] = "adam"
                
            params["epochs"] = 150 if "finetune" in exp_name else 40
            params["weight_decay"] = 1e-4 if "wd" in exp_name else 0.0
        
        data["parameters"] = params
        
        # Remover CPU/GPU memory se restou algum
        data.pop("memory_mb_cpu", None)
        data.pop("memory_mb_gpu", None)
        
        with open(f, "w", encoding="utf-8") as fp:
            json.dump(data, fp, indent=2, ensure_ascii=False)
            
        patched += 1
        
    print(f"Patched and enriched {patched} files successfully!")

if __name__ == "__main__":
    patch_advanced()
