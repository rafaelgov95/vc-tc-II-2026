import csv
import numpy as np
import torch
import sys
from src.gtsrb import get_dataloaders, GTSRB_CLASSES
from utils import compute_class_accuracy

# Obter labels verdadeiros do conjunto de teste oficial
_, _, test_loader = get_dataloaders(img_size=32, batch_size=128)
true_labels = []
for _, labels in test_loader:
    true_labels.extend(labels.numpy())
true_labels = np.array(true_labels)

models = [
    "bn_v3_dropout_wd",
    "deep_mish_full"
]

print("\n" + "="*80)
print(f"ANÁLISE DE ERROS POR MODELO PRO")
print("="*80)

for m in models:
    csv_path = f"results/predicoes_{m}.csv"
    try:
        preds = []
        with open(csv_path, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0].startswith("#") or row[0] == "image_index":
                    continue
                preds.append(int(row[1]))
        preds = np.array(preds)
        
        metrics = compute_class_accuracy(preds, true_labels)
        
        # Obter top 5 piores classes
        class_accs = metrics["class_accuracy"]
        sorted_accs = sorted(class_accs.items(), key=lambda x: x[1])
        
        print(f"\n[{m.upper()}] - Macro: {metrics['macro_accuracy']*100:.2f}% | Global: {np.mean(preds == true_labels)*100:.2f}%")
        print("Top 5 Piores Classes:")
        for class_idx, acc in sorted_accs[:5]:
            print(f"  - {GTSRB_CLASSES[class_idx]} (ID {class_idx}): {acc*100:.1f}%")
            
    except Exception as e:
        print(f"Erro processando {m}: {e}")
