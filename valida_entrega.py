import csv
import os
from collections import defaultdict

def test_submission(csv_file="RAFAELVIANA_RESULTS.csv", gt_file="data/gtsrb/GT-final_test.csv"):
    if not os.path.exists(csv_file):
        print(f"❌ ERRO: Arquivo '{csv_file}' não encontrado!")
        print("Você precisa primeiro gerar o arquivo final ou renomear o CSV do modelo campeão.")
        return

    if not os.path.exists(gt_file):
        print(f"❌ ERRO: Gabarito '{gt_file}' não encontrado!")
        return

    # 1. Carregar Gabarito (Ground Truth) em ordem
    true_labels = []
    with open(gt_file, mode='r') as f:
        reader = csv.reader(f, delimiter=';')
        header = next(reader)
        for row in reader:
            class_id = int(row[7])
            true_labels.append(class_id)
            
    # 2. Carregar Predições em ordem
    predictions = []
    with open(csv_file, mode='r') as f:
        reader = csv.reader(f, delimiter=',')
        for row in reader:
            if not row or row[0].startswith("#") or row[0] == "image_index":
                continue
            pred_id = int(row[1])
            predictions.append(pred_id)

    # 3. Comparação e Métricas
    if len(predictions) != len(true_labels):
        print(f"❌ ERRO: O número de predições ({len(predictions)}) é diferente do número de imagens no gabarito ({len(true_labels)})!")
        return

    correct = 0
    total = len(true_labels)
    
    class_correct = defaultdict(int)
    class_total = defaultdict(int)

    for true_label, pred_label in zip(true_labels, predictions):
        class_total[true_label] += 1
        if pred_label == true_label:
            correct += 1
            class_correct[true_label] += 1

    # Global Accuracy
    global_acc = correct / total if total > 0 else 0

    # Macro Accuracy
    macro_acc = 0
    num_classes = 43
    for c in range(num_classes):
        if class_total[c] > 0:
            macro_acc += (class_correct[c] / class_total[c])
    macro_acc /= num_classes

    # Relatório
    print("="*50)
    print("🏆 RELATÓRIO DE VALIDAÇÃO DA ENTREGA 🏆")
    print("="*50)
    print(f"Arquivo testado: {csv_file}")
    print(f"Total de Imagens: {total}")
    print(f"Acertos: {correct}")
    print("-" * 50)
    print(f"🎯 Global Accuracy: {global_acc * 100:.2f}%")
    print(f"📊 Macro Accuracy:  {macro_acc * 100:.2f}%")
    print("-" * 50)
    
    if global_acc >= 0.995:
        print("✅ SUCESSO!")
    else:
        print("⚠️ AVISO: A acurácia está abaixo de 99.50%. Verifique se o CSV é do modelo certo.")
    print("="*50)

if __name__ == "__main__":
    # Testar primeiro com o arquivo padrão que você vai entregar
    test_submission("RAFAELVIANA_RESULTS.csv")
    
    # Se ele ainda não existir, você pode testar o resultado salvo na pasta results:
    if not os.path.exists("RAFAELVIANA_RESULTS.csv"):
        print("\nTestando o arquivo gerado na pasta results como demonstração:")
        test_submission("results/predicoes_wideresnet_18_4.csv")
