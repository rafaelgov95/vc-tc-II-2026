import csv
import numpy as np
from src.gtsrb import get_dataloaders, GTSRB_CLASSES
from utils import compute_class_accuracy, print_metrics

def main():
    _, _, test_loader = get_dataloaders(img_size=32, batch_size=128)
    labels = []
    for _, batch_labels in test_loader:
        labels.extend(batch_labels.tolist())
    labels = np.array(labels)
    
    preds = []
    with open("results/RAFAELVIANA_RESULTS.csv", "r") as f:
        # Pula a primeira linha se for comentario
        first_line = f.readline()
        if not first_line.startswith('#'):
            f.seek(0)
            
        reader = csv.DictReader(f)
        for row in reader:
            if 'predicted_class' in row:
                preds.append(int(row['predicted_class']))
            else:
                print("Row keys:", row.keys())
    preds = np.array(preds)
    
    metrics = compute_class_accuracy(preds, labels)
    print_metrics(metrics, "Campeão")

if __name__ == '__main__':
    main()
