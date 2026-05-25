import os
import csv
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.gtsrb import get_dataloaders, GTSRB_CLASSES
from utils import compute_class_accuracy, confusion_matrix, plot_confusion_matrix, plot_class_accuracy

def plot_top5_bottom5(top5, bottom5, save_dir, title_prefix):
    """Gera gráficos de barras horizontais para Top 5 e Bottom 5."""
    os.makedirs(save_dir, exist_ok=True)
    
    # Bottom 5
    plt.figure(figsize=(10, 6))
    names = [f"[{c}] {name[:30]}" for c, name, acc in bottom5]
    accs = [acc * 100 for c, name, acc in bottom5]
    plt.barh(names, accs, color="#e74c3c")
    plt.xlabel("Acurácia (%)")
    plt.title(f"Bottom 5 Piores Classes - {title_prefix}")
    for i, acc in enumerate(accs):
        plt.text(acc + 0.5, i, f"{acc:.2f}%", va='center')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "bottom5_classes.png"), dpi=300)
    plt.close()
    
    # Top 5
    plt.figure(figsize=(10, 6))
    names = [f"[{c}] {name[:30]}" for c, name, acc in top5]
    accs = [acc * 100 for c, name, acc in top5]
    plt.barh(names, accs, color="#2ecc71")
    plt.xlabel("Acurácia (%)")
    plt.title(f"Top 5 Melhores Classes - {title_prefix}")
    for i, acc in enumerate(accs):
        plt.text(max(0, acc - 5), i, f"{acc:.2f}%", va='center', color='white' if acc > 10 else 'black')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "top5_classes.png"), dpi=300)
    plt.close()

def plot_samples(correct, incorrect, class_names, save_dir, title_prefix):
    """Plota exemplos de predições corretas e incorretas."""
    os.makedirs(save_dir, exist_ok=True)
    
    def denorm(t):
        std = torch.tensor([0.2724, 0.2608, 0.2669]).view(3, 1, 1)
        mean = torch.tensor([0.3337, 0.3064, 0.3171]).view(3, 1, 1)
        t = t * std + mean
        return torch.clamp(t, 0, 1).permute(1, 2, 0).numpy()
        
    for name, samples in [("correct_examples.png", correct), ("incorrect_examples.png", incorrect)]:
        if not samples:
            continue
            
        fig, axes = plt.subplots(1, len(samples), figsize=(15, 3))
        if len(samples) == 1:
            axes = [axes]
            
        for ax, (img, true_lbl, pred_lbl) in zip(axes, samples):
            ax.imshow(denorm(img))
            ax.axis("off")
            true_name = class_names[true_lbl][:20]
            pred_name = class_names[pred_lbl][:20]
            
            color = "green" if true_lbl == pred_lbl else "red"
            ax.set_title(f"T: {true_name}\nP: {pred_name}", color=color, fontsize=9)
            
        plt.suptitle(f"{'Corretas' if 'correct' in name else 'Incorretas'} - {title_prefix}", y=1.05)
        plt.savefig(os.path.join(save_dir, name), bbox_inches='tight', dpi=300)
        plt.close()

def main():
    print("Iniciando geração de imagens via CSV...")
    
    _, _, test_loader = get_dataloaders(img_size=64, batch_size=128)
    
    true_labels = []
    images_list = []
    for imgs, labels in test_loader:
        true_labels.extend(labels.numpy())
        for img in imgs:
            images_list.append(img)
    true_labels = np.array(true_labels)
    
    csv_path = "RAFAELVIANA_RESULTS.csv"
    preds = []
    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].startswith("#") or row[0] == "image_index":
                continue
            preds.append(int(row[1]))
    preds = np.array(preds)
    
    metrics = compute_class_accuracy(preds, true_labels)
    cm = confusion_matrix(preds, true_labels)
    
    correct_samples, incorrect_samples = [], []
    for i in range(len(preds)):
        img = images_list[i]
        label = true_labels[i]
        pred = preds[i]
        if pred == label:
            if len(correct_samples) < 5:
                correct_samples.append((img, label, pred))
        else:
            if len(incorrect_samples) < 5:
                incorrect_samples.append((img, label, pred))
                
        if len(correct_samples) == 5 and len(incorrect_samples) == 5:
            break
            
    exp_name = "WideResNet 64x64 Campeã"
    save_dir = "Latex/src/img"
    os.makedirs(save_dir, exist_ok=True)
    
    plot_confusion_matrix(cm, os.path.join(save_dir, "confusion_matrix.png"), f"Matriz de Confusao - {exp_name}")
    plot_class_accuracy(metrics["class_accuracy"], os.path.join(save_dir, "accuracy_per_class.png"), f"Acuracia por Classe - {exp_name}")
    
    plot_top5_bottom5(metrics["top5"], metrics["bottom5"], save_dir, exp_name)
    
    plot_samples(correct_samples, incorrect_samples, GTSRB_CLASSES, save_dir, exp_name)
    
    print("Sucesso! Imagens geradas com base no CSV da WideResNet-18.")

if __name__ == "__main__":
    main()
