import csv
import numpy as np
from src.gtsrb import get_dataloaders, GTSRB_CLASSES

def get_metrics(preds_csv, labels):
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
        
    acc = np.sum(np.diag(cm)) / np.sum(cm)
    
    # Macro avg
    precisions = []
    recalls = []
    f1s = []
    for i in range(43):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp
        
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)
        
    prec = np.mean(precisions)
    rec = np.mean(recalls)
    f1 = np.mean(f1s)
    
    confusions = []
    for i in range(43):
        for j in range(43):
            if i != j and cm[i, j] > 0:
                confusions.append((i, j, cm[i, j]))
                
    confusions.sort(key=lambda x: x[2], reverse=True)
    top_conf = confusions[:5]
    
    return acc, prec, rec, f1, top_conf

def format_latex(exp, cap_metrics, cap_conf, label_prefix, acc, prec, rec, f1, top_conf):
    lines = []
    lines.append(r"\begin{table}[H]")
    lines.append(r"    \centering")
    lines.append(f"    \\caption{{{cap_metrics}}}")
    lines.append(r"    \begin{tabular}{lcccc}")
    lines.append(r"    \toprule")
    lines.append(r"    \textbf{Métrica} & \textbf{Global} & \textbf{Precisão (M)} & \textbf{Recall (M)} & \textbf{F1-Score (M)} \\ \midrule")
    lines.append(f"    Resultado & {acc*100:.2f}\\% & {prec*100:.2f}\\% & {rec*100:.2f}\\% & {f1*100:.2f}\\% \\\\ \\bottomrule")
    lines.append(r"    \end{tabular}")
    lines.append(f"    \\label{{{label_prefix}_metrics}}")
    lines.append(r"\end{table}")
    lines.append("")
    
    lines.append(r"\begin{table}[H]")
    lines.append(r"    \centering")
    lines.append(f"    \\caption{{{cap_conf}}}")
    lines.append(r"    \begin{tabular}{|l|l|c|}")
    lines.append(r"    \hline")
    lines.append(r"    \textbf{Classe Real (True)} & \textbf{Classe Predita (Pred)} & \textbf{Erros} \\")
    lines.append(r"    \hline")
    for t, p, count in top_conf:
        lines.append(f"    {t} - {GTSRB_CLASSES[t]} & {p} - {GTSRB_CLASSES[p]} & {count} \\\\")
    lines.append(r"    \hline")
    lines.append(r"    \end{tabular}")
    lines.append(f"    \\label{{{label_prefix}_cm}}")
    lines.append(r"\end{table}")
    
    return "\n".join(lines)

def main():
    _, _, test_loader = get_dataloaders(img_size=32, batch_size=128)
    labels = []
    for _, lbl in test_loader:
        labels.extend(lbl.numpy().tolist())
        
    exps = [
        ("baseline_v2_adam", "Métricas de Classificação - Experimento 1", "Principais Confusões - Experimento 1", "tab:exp1"),
        ("baseline_bn_v2_adam", "Métricas de Classificação - Experimento 2", "Principais Confusões - Experimento 2", "tab:exp2"),
        ("bn_v2_aug_strong", "Métricas de Classificação - Experimento 3", "Principais Confusões - Experimento 3", "tab:exp3"),
        ("resnet18_pro", "Métricas de Classificação - ResNet-18", "Principais Confusões - ResNet-18", "tab:exp_resnet"),
        ("vgg11_bn_pro", "Métricas de Classificação - VGG-11", "Principais Confusões - VGG-11", "tab:exp_vgg"),
        ("v7_pyramid_runall", "Métricas de Classificação - V7 Pyramid (Sem SWA)", "Principais Confusões - V7 Pyramid", "tab:exp_v7"),
        ("v7_pyramid_clahe_swa", "Métricas de Classificação - Campeão Supremo (V7+SWA)", "Principais Confusões - Campeão Supremo", "tab:exp_final")
    ]
    
    with open("latex_all_tables.txt", "w") as f:
        for exp, cm, cc, lp in exps:
            csv_file = f"results/predicoes_{exp}.csv"
            acc, prec, rec, f1, top_conf = get_metrics(csv_file, labels)
            latex = format_latex(exp, cm, cc, lp, acc, prec, rec, f1, top_conf)
            f.write(f"=== {exp} ===\n{latex}\n\n")
            print(f"=== {exp} ===\n{latex}\n")

if __name__ == '__main__':
    main()
