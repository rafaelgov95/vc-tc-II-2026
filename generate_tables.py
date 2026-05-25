import csv
import torch
import numpy as np
from src.gtsrb import get_dataloaders, GTSRB_CLASSES

def get_top_confusions(preds_csv, labels, top_k=5):
    preds = []
    with open(preds_csv, "r") as f:
        first = f.readline()
        if not first.startswith('#'):
            f.seek(0)
        reader = csv.DictReader(f)
        for row in reader:
            if 'predicted_class' in row:
                preds.append(int(row['predicted_class']))
                
    cm = np.zeros((43, 43), dtype=int)
    for t, p in zip(labels, preds):
        cm[t, p] += 1
        
    confusions = []
    for i in range(43):
        for j in range(43):
            if i != j and cm[i, j] > 0:
                confusions.append((i, j, cm[i, j]))
                
    confusions.sort(key=lambda x: x[2], reverse=True)
    return confusions[:top_k]

def format_latex_table(confusions, caption, label):
    lines = []
    lines.append(r"\begin{table}[H]")
    lines.append(r"    \centering")
    lines.append(r"    \begin{tabular}{|l|l|c|}")
    lines.append(r"    \hline")
    lines.append(r"    \textbf{Classe Real (True)} & \textbf{Classe Predita (Pred)} & \textbf{Qtd de Erros} \\")
    lines.append(r"    \hline")
    for t, p, count in confusions:
        t_name = GTSRB_CLASSES[t]
        p_name = GTSRB_CLASSES[p]
        lines.append(f"    {t} - {t_name} & {p} - {p_name} & {count} \\\\")
    lines.append(r"    \hline")
    lines.append(r"    \end{tabular}")
    lines.append(f"    \\caption{{{caption}}}")
    lines.append(f"    \\label{{{label}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines)

def main():
    _, _, test_loader = get_dataloaders(img_size=32, batch_size=128)
    labels = []
    for _, lbl in test_loader:
        labels.extend(lbl.numpy().tolist())
        
    exps = [
        ("baseline_v2_adam", "Tabela de Confusões Frequentes - Experimento 1 (Baseline)", "tab:cm_exp1"),
        ("baseline_bn_v2_adam", "Tabela de Confusões Frequentes - Experimento 2 (Batch Normalization)", "tab:cm_exp2"),
        ("bn_v2_aug_strong", "Tabela de Confusões Frequentes - Experimento 3 (Data Augmentation Forte)", "tab:cm_exp3"),
        ("resnet18_pro", "Tabela de Confusões Frequentes - ResNet-18", "tab:cm_resnet"),
        ("vgg11_bn_pro", "Tabela de Confusões Frequentes - VGG-11", "tab:cm_vgg"),
        ("v7_pyramid_runall", "Tabela de Confusões Frequentes - V7 Pyramid (Sem SWA)", "tab:cm_v7"),
        ("v7_pyramid_clahe_swa", "Tabela de Confusões Frequentes - Modelo Campeão Supremo (V7+SWA)", "tab:cm_final")
    ]
    
    with open("latex_tables.txt", "w") as f:
        for exp, cap, lab in exps:
            csv_file = f"results/predicoes_{exp}.csv"
            top_conf = get_top_confusions(csv_file, labels, top_k=5)
            latex = format_latex_table(top_conf, cap, lab)
            f.write(f"=== {exp} ===\n{latex}\n\n")
            print(f"=== {exp} ===")
            print(latex)
            print()

if __name__ == '__main__':
    main()
