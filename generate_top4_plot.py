import csv
import matplotlib.pyplot as plt
import numpy as np

def generate_plot():
    # Carregar resultados
    rows = []
    try:
        with open("results/COMPILADO_MODELOS.csv", "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)
    except Exception as e:
        print(f"Erro ao carregar CSV: {e}")
        return

    # Modelos alvo
    target_models = [
        "bn_v9_dropout_wd",
        "v7_pyramid_clahe_swa",
        "wideresnet_18_4",
        "wideresnet_18_4_1_64_64"
    ]
    
    # Nomes bonitos para o gráfico
    model_labels = {
        "bn_v9_dropout_wd": "BasicBlock\n(bn_v9_dropout_wd)",
        "v7_pyramid_clahe_swa": "Pyramid CLAHE SWA\n(v7)",
        "wideresnet_18_4": "WideResNet-18\n(32x32)",
        "wideresnet_18_4_1_64_64": "WideResNet-18\n(64x64 Campeã)"
    }

    # Filtrar
    filtered_data = {t: {"global": 0.0, "macro": 0.0} for t in target_models}
    found = 0
    for r in rows:
        mname = r["Model Name"]
        if mname in target_models:
            filtered_data[mname]["global"] = float(r["Global Acc"]) * 100
            filtered_data[mname]["macro"] = float(r["Macro Acc"]) * 100
            found += 1
            
    # Se algum modelo não for encontrado, avisar
    if found != 4:
        print(f"Atenção: Apenas {found} modelos encontrados dos 4 esperados.")
        
    names = [model_labels[m] for m in target_models]
    global_accs = [filtered_data[m]["global"] for m in target_models]
    macro_accs = [filtered_data[m]["macro"] for m in target_models]

    # Plotar
    plt.style.use('ggplot')
    fig, ax = plt.subplots(figsize=(12, 7))

    x = np.arange(len(names))
    width = 0.35

    rects1 = ax.bar(x - width/2, global_accs, width, label='Global Accuracy', color='#2ecc71', edgecolor='black', linewidth=1)
    rects2 = ax.bar(x + width/2, macro_accs, width, label='Macro Accuracy', color='#3498db', edgecolor='black', linewidth=1)

    ax.set_ylabel('Acurácia (%)', fontsize=14, fontweight='bold')
    ax.set_title('Top 4 Arquiteturas: Melhor BasicBlock vs Elite Experimental', fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=12, rotation=0)
    ax.legend(fontsize=12, loc='lower right')

    # Ajustar limite Y para dar zoom no topo (já que todos são >98%)
    ax.set_ylim([98.5, 100.0])

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=11, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)

    fig.tight_layout()
    plt.savefig("Latex/src/img/final_top4_comparison.png", dpi=300, bbox_inches='tight')
    print("Gráfico salvo em Latex/src/img/final_top4_comparison.png")

if __name__ == "__main__":
    generate_plot()
