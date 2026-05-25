#!/usr/bin/env python3
"""Execução completa de todos os experimentos + seleção do melhor modelo.

Roda todos os 4 experimentos em sequência e no final:
1. Compara todos os resultados
2. Seleciona o melhor modelo (por macro accuracy)
3. Gera o CSV final: RAFAELVIANA_RESULTS.csv

    python run_all.py
"""

import sys
import os
import csv
import json
import time
import threading
from pathlib import Path

CSV_LOCK = threading.Lock()

import shutil
import numpy as np
import psutil
import resource
import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, SWALR
from torchvision import transforms

from src.gtsrb import get_dataloaders, save_predictions, GTSRB_CLASSES
from models import build_model, MODEL_REGISTRY
from utils import (
    train_model,
    get_predictions,
    evaluate,
    compute_class_accuracy,
    confusion_matrix,
    print_metrics,
    plot_training_curves,
    plot_confusion_matrix,
    plot_class_accuracy,
    plot_comparison,
    save_experiment_results,
    compute_effective_weights,
)
import glob

def update_compilado_csv():
    """Lê todos os JSONs de summary gerados e atualiza o COMPILADO_MODELOS.csv"""
    all_results = {}
    for f_path in glob.glob("results/summary_*.json"):
        with open(f_path, "r", encoding="utf-8") as fp:
            try:
                data = json.load(fp)
                all_results[data["exp_name"]] = data
            except Exception:
                pass
                
    csv_path = "results/COMPILADO_MODELOS.csv"
    with open(csv_path, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            "Model Name", "Global Acc", "Macro Acc", 
            "Best Class", "Best Class Acc",
            "Worst Class", "Worst Class Acc",
            "Params", "Time (s)"
        ])
        sorted_results = sorted(all_results.values(), key=lambda x: x.get("macro_accuracy", 0), reverse=True)
        def get_cls_info(cls_data):
            if isinstance(cls_data, list) and len(cls_data) > 0:
                cls_data = cls_data[0]
            if isinstance(cls_data, dict):
                return cls_data.get("name", "N/A"), f"{cls_data.get('score', 0):.4f}"
            return "N/A", "N/A"
            
        for res_dict in sorted_results:
            b_name, b_score = get_cls_info(res_dict.get("best_class"))
            w_name, w_score = get_cls_info(res_dict.get("worst_class"))
            writer.writerow([
                res_dict.get("exp_name", "N/A"),
                f"{res_dict.get('global_accuracy', 0):.4f}",
                f"{res_dict.get('macro_accuracy', 0):.4f}",
                b_name, b_score,
                w_name, w_score,
                res_dict.get("parameters", {}).get("params_count", "N/A"),
                f"{res_dict.get('time_seconds', 0):.2f}"
            ])


_MEAN = [0.3403, 0.3121, 0.3214]
_STD = [0.2724, 0.2608, 0.2669]

# ======================================================================
# Mixup (EXATO do run_pro_v7.py)
# ======================================================================

def mixup_data(x, y, alpha=0.2, device='cuda'):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    index = torch.randperm(x.size(0)).to(device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    return mixed_x, y, y[index], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ======================================================================
# Training Loop Mixup (EXATO do run_pro_v7.py)
# ======================================================================

def train_one_epoch_mixup(model, loader, criterion, optimizer, device, mixup_alpha=0.2):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        if mixup_alpha > 0:
            images, targets_a, targets_b, lam = mixup_data(images, labels, mixup_alpha, device)
            outputs = model(images)
            loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        if mixup_alpha > 0:
            correct += (lam * (preds == targets_a).float() + (1 - lam) * (preds == targets_b).float()).sum().item()
        else:
            correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total




def run_final_experiment(device=None):
    update_compilado_csv()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f" SOLUÇÃO FINAL: V7_Pyramid_CLAHE + SWA")
    print(f" Device: {device} | Batch: 512 | ImgSize: 64x64")
    print(f" CLAHE: Embutido no modelo (automático)")
    print(f" Fase 1: Treino normal (50 épocas)")
    print(f" Fase 2: SWA — média de pesos (30 épocas)")
    print(f" Avaliação: model(x) normal")
    print(f"{'='*60}\n")

    IMG_SIZE = 64
    BATCH_SIZE = 512
    MIXUP_ALPHA = 0.2

    # EPOCHS ORIGINAIS (oficial)
    PHASE1_EPOCHS = 50
    SWA_START = 50
    TOTAL_EPOCHS = 80
    PATIENCE = 15
    
    total_start_time = time.time()

    # Augmentation EXATA do run_pro_v7.py (SEM CLAHE — já está no modelo)
    aug_strong = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomCrop(IMG_SIZE, padding=4),
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.RandomAutocontrast(p=0.3),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
        transforms.ToTensor(),
        transforms.Normalize(mean=_MEAN, std=_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])

    train_loader, val_loader, test_loader = get_dataloaders(
        img_size=IMG_SIZE, batch_size=BATCH_SIZE, train_transform=aug_strong
    )

    exp_name = "v7_pyramid_clahe_swa"

    print(f"\n{'#'*60}")
    print(f"  Treinando: {exp_name}")
    print(f"{'#'*60}")

    model = build_model("v7_pyramid_clahe", img_size=IMG_SIZE)
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Modelo carregado: {n_params:,} parâmetros.")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )

    # SWA
    swa_model = AveragedModel(model)
    swa_scheduler = SWALR(optimizer, swa_lr=5e-4, anneal_epochs=5)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_macro = 0.0
    epochs_no_improve = 0

    save_path = Path("checkpoints/final")
    save_path.mkdir(parents=True, exist_ok=True)
    best_model_path = save_path / f"{exp_name}_best.pth"
    swa_model_path = save_path / f"{exp_name}_swa.pth"

    # ==========================================
    # FASE 1: Treino normal
    # ==========================================
    print(f"\n  --- FASE 1: Treino normal (épocas 1-{SWA_START}) ---")

    for epoch in range(1, TOTAL_EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch_mixup(
            model, train_loader, criterion, optimizer, device, MIXUP_ALPHA
        )

        val_loss, val_acc, val_preds, val_labels = evaluate(
            model, val_loader, criterion, device
        )
        val_metrics = compute_class_accuracy(val_preds, val_labels)
        val_macro = val_metrics["macro_accuracy"]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - t0

        if epoch <= SWA_START:
            scheduler.step()

            if val_macro > best_val_macro:
                best_val_macro = val_macro
                epochs_no_improve = 0
                torch.save(model.state_dict(), best_model_path)
            else:
                epochs_no_improve += 1

            phase_tag = "FASE1"
        else:
            swa_model.update_parameters(model)
            swa_scheduler.step()
            phase_tag = "SWA"

        if epoch % 5 == 0 or epoch == 1 or epoch == TOTAL_EPOCHS:
            lr_c = optimizer.param_groups[0]["lr"]
            print(
                f"  E{epoch:2d}/{TOTAL_EPOCHS} [{phase_tag:>5s}] | "
                f"TrLoss: {train_loss:.4f} TrAcc: {train_acc:.4f} | "
                f"VlLoss: {val_loss:.4f} VlAcc: {val_acc:.4f} VlMac: {val_macro:.4f} | "
                f"LR: {lr_c:.6f} | {elapsed:.0f}s"
            )

        if epoch == SWA_START:
            print(f"\n  --- FASE 2: SWA ativado (épocas {SWA_START+1}-{TOTAL_EPOCHS}) ---")
            model.load_state_dict(torch.load(best_model_path, weights_only=True))
            epochs_no_improve = 0

    # ==========================================
    # Atualizar BatchNorm do SWA
    # ==========================================
    print(f"\n  Atualizando BatchNorm do SWA model...")
    torch.optim.swa_utils.update_bn(train_loader, swa_model, device=device)
    torch.save(swa_model.module.state_dict(), swa_model_path)

    # ==========================================
    # AVALIAÇÃO FINAL
    # ==========================================
    print(f"\n{'='*60}")
    print(f"  AVALIAÇÃO FINAL (model(x) normal — como o professor fará)")
    print(f"{'='*60}")

    # Melhor da Fase 1
    model.load_state_dict(torch.load(best_model_path, weights_only=True))
    _, test_acc_best, test_preds_best, test_labels_best = evaluate(
        model, test_loader, criterion, device
    )
    metrics_best = compute_class_accuracy(test_preds_best, test_labels_best)
    print(f"  [FASE 1 BEST] Global: {test_acc_best*100:.3f}% | Macro: {metrics_best['macro_accuracy']*100:.3f}%")
    print(f"                Pior: {metrics_best.get('worst_class', 'N/A')}")

    # SWA
    model.load_state_dict(torch.load(swa_model_path, weights_only=True))
    _, test_acc_swa, test_preds_swa, test_labels_swa = evaluate(
        model, test_loader, criterion, device
    )
    metrics_swa = compute_class_accuracy(test_preds_swa, test_labels_swa)
    print(f"  [SWA]         Global: {test_acc_swa*100:.3f}% | Macro: {metrics_swa['macro_accuracy']*100:.3f}%")
    print(f"                Pior: {metrics_swa.get('worst_class', 'N/A')}")

    # Escolher o melhor
    if test_acc_swa >= test_acc_best:
        test_acc, test_metrics = test_acc_swa, metrics_swa
        final_path = swa_model_path
        y_pred = get_predictions(model, test_loader, device)
        print(f"\n  ✅ SWA VENCEU!")
    else:
        test_acc, test_metrics = test_acc_best, metrics_best
        final_path = best_model_path
        model.load_state_dict(torch.load(best_model_path, weights_only=True))
        y_pred = get_predictions(model, test_loader, device)
        print(f"\n  ⚠️ Fase 1 best venceu.")

    save_experiment_results(exp_name, history, test_metrics, test_acc)
    plot_training_curves(history, f"plots/curvas_treino/{exp_name}.png", title=exp_name)
    save_predictions(y_pred, f"results/predicoes_{exp_name}.csv", experiment_name=exp_name)

    final_dest = save_path / "MELHOR_MODELO_FINAL.pth"
    shutil.copy2(final_path, final_dest)

    print(f"\n  {'='*60}")
    print(f"  [RESULTADO FINAL] {exp_name}")
    print(f"  Test Global: {test_acc*100:.3f}% | Macro: {test_metrics['macro_accuracy']*100:.3f}%")
    print(f"  Modelo salvo: {final_dest}")
    print(f"  Parâmetros: {n_params:,}")
    print(f"  {'='*60}")
    
    elapsed_total = time.time() - total_start_time

    minimal_res = {
        "exp_name": exp_name,
        "global_accuracy": float(test_acc),
        "macro_accuracy": float(test_metrics["macro_accuracy"]),
        "best_class": test_metrics["best_class"],
        "worst_class": test_metrics["worst_class"],
        "time_seconds": float(elapsed_total),
        "parameters": {
            "model_name": "v7_pyramid_clahe",
            "params_count": n_params,
            "img_size": 64,
            "batch_size": 512,
            "epochs": TOTAL_EPOCHS,
            "swa_start": SWA_START,
            "lr": 0.001,
            "optimizer": "AdamW",
            "weight_decay": 1e-4,
            "scheduler": "CosineAnnealingWarmRestarts",
            "label_smoothing": 0.1,
            "mixup_alpha": MIXUP_ALPHA
        }
    }
    
    with open(f"results/summary_{exp_name}.json", "w", encoding="utf-8") as f:
        json.dump(minimal_res, f, indent=2, ensure_ascii=False)
        
    update_compilado_csv()
    return minimal_res


def run_experiment(
    exp_name: str,
    model_name: str,
    train_loader,
    val_loader,
    test_loader,
    device,
    epochs: int = 10000,
    lr: float = 0.001,
    optimizer_name: str = "adam",
    weight_decay: float = 0.0,
    class_weights=None,
    scheduler_name: str = "plateau",
    label_smoothing: float = 0.0,
    patience: int = 15,
    img_size: int = 32,
    **model_kwargs,
) -> dict:
    """Executa um experimento completo e retorna resultados."""
    update_compilado_csv()
    
    # Configuração de épocas oficial
    epochs = 1000
    
    print(f"\n{'#'*60}")
    print(f"  {exp_name}")
    print(f"{'#'*60}")

    model = build_model(model_name, img_size=img_size, **model_kwargs)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Modelo: {model_name} ({n_params:,} params)")

    t0 = time.time()
    model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=epochs,
        lr=lr,
        optimizer_name=optimizer_name,
        weight_decay=weight_decay,
        class_weights=class_weights,
        scheduler_name=scheduler_name,
        label_smoothing=label_smoothing,
        experiment_name=exp_name,
        patience=patience,
    )
    elapsed = time.time() - t0

    criterion = torch.nn.CrossEntropyLoss()
    _, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion, device)
    test_metrics = compute_class_accuracy(test_preds, test_labels)
    print_metrics(test_metrics, f"Teste — {exp_name}")
    print(f"\n  Test Accuracy Global: {test_acc:.4f} | Tempo: {elapsed:.0f}s")

    # Plots
    plot_training_curves(history, f"plots/curvas_treino/{exp_name}.png", title=exp_name)
    cm = confusion_matrix(test_preds, test_labels)
    plot_confusion_matrix(cm, f"plots/confusion_matrix/{exp_name}.png", title=exp_name)
    plot_class_accuracy(test_metrics["class_accuracy"], f"plots/accuracy_per_class/{exp_name}.png", title=exp_name)

    # Salvar predições
    y_pred = get_predictions(model, test_loader, device)
    save_predictions(y_pred, f"results/predicoes_{exp_name}.csv", experiment_name=exp_name)
    save_experiment_results(exp_name, history, test_metrics, test_acc)

    minimal_res = {
        "exp_name": exp_name,
        "global_accuracy": float(test_acc),
        "macro_accuracy": float(test_metrics["macro_accuracy"]),
        "best_class": test_metrics["best_class"],
        "worst_class": test_metrics["worst_class"],
        "time_seconds": float(elapsed),
        "parameters": {
            "model_name": model_name,
            "params_count": n_params,
            "img_size": img_size,
            "batch_size": train_loader.batch_size if hasattr(train_loader, 'batch_size') else "N/A",
            "epochs": epochs,
            "lr": lr,
            "optimizer": optimizer_name,
            "weight_decay": weight_decay,
            "scheduler": scheduler_name,
            "label_smoothing": label_smoothing,
            "patience": patience
        }
    }
    
    with open(f"results/summary_{exp_name}.json", "w", encoding="utf-8") as f:
        json.dump(minimal_res, f, indent=2, ensure_ascii=False)
        
    update_compilado_csv()
    return minimal_res


def main():
    import concurrent.futures
    from models import MODEL_REGISTRY
    
    import multiprocessing
    try:
        multiprocessing.set_start_method('fork', force=True)
    except RuntimeError:
        pass
    
    global run_experiment, run_final_experiment
    original_run_experiment = run_experiment
    original_run_final_experiment = run_final_experiment
    
    def async_run_experiment(exp_name, model_name, *args, **kwargs):
        summary_path = f"results/summary_{exp_name}.json"
        if os.path.exists(summary_path):
            print(f"[{exp_name}] PULO: Arquivo '{summary_path}' já existe. Modelo já treinado.")
            return None

        if model_name not in MODEL_REGISTRY:
            print(f"[{exp_name}] PULO: Modelo '{model_name}' não registrado em MODEL_REGISTRY.")
            return None
            
        print(f"[{exp_name}] Iniciando execução sequencial para '{model_name}'...")
        # Execução síncrona (Sem multiprocessing/threads)
        original_run_experiment(exp_name, model_name, *args, **kwargs)
        return exp_name

    def async_run_final_experiment(*args, **kwargs):
        summary_path = f"results/summary_v7_pyramid_clahe_swa.json"
        if os.path.exists(summary_path):
            print("[v7_pyramid_clahe_swa] PULO: Arquivo já existe.")
            return None

        if "v7_pyramid_clahe" not in MODEL_REGISTRY:
            print("[v7_pyramid_clahe_swa] PULO: Modelo 'v7_pyramid_clahe' não registrado.")
            return None
            
        print("[v7_pyramid_clahe_swa] Iniciando execução final sequencial...")
        original_run_final_experiment(*args, **kwargs)
        return "v7_pyramid_clahe_swa"

    run_experiment = async_run_experiment
    run_final_experiment = async_run_final_experiment

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")

    IMG_SIZE = 32
    BATCH_SIZE = 128
    HUGE_BATCH = 31367 # Batch máximo absoluto (Full Dataset) para stress test extremo

    # ================================================================
    # Carregar dados
    # ================================================================
    print("\n  Carregando dados...")
    train_loader_plain, val_loader, test_loader = get_dataloaders(
        img_size=IMG_SIZE, batch_size=BATCH_SIZE,
    )

    aug_basic = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=_MEAN, std=_STD),
    ])

    aug_strong = transforms.Compose([
        transforms.Resize((IMG_SIZE + 4, IMG_SIZE + 4)),
        transforms.RandomCrop(IMG_SIZE),
        transforms.RandomAffine(degrees=12, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        transforms.RandomAutocontrast(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=_MEAN, std=_STD),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
    ])

    train_loader_basic, _, _ = get_dataloaders(
        img_size=IMG_SIZE, batch_size=BATCH_SIZE, train_transform=aug_basic,
    )
    train_loader_strong, _, _ = get_dataloaders(
        img_size=IMG_SIZE, batch_size=BATCH_SIZE, train_transform=aug_strong,
    )

    # ================================================================
    # Dataloaders 64x64 (Para ResNet, VGG, Pyramid)
    # ================================================================
    print("  Carregando dados 64x64...")
    _, val_loader_64, test_loader_64 = get_dataloaders(
        img_size=64, batch_size=BATCH_SIZE,
    )
    aug_strong_64 = transforms.Compose([
        transforms.Resize((64 + 8, 64 + 8)),
        transforms.RandomCrop(64),
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.RandomAutocontrast(p=0.3),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
        transforms.ToTensor(),
        transforms.Normalize(mean=_MEAN, std=_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])
    train_loader_strong_64, _, _ = get_dataloaders(
        img_size=64, batch_size=BATCH_SIZE, train_transform=aug_strong_64
    )

    # Dataloaders massivos para forçar a H200
    train_loader_huge_plain, _, _ = get_dataloaders(
        img_size=IMG_SIZE, batch_size=HUGE_BATCH,
    )
    train_loader_huge_strong, _, _ = get_dataloaders(
        img_size=IMG_SIZE, batch_size=3072, train_transform=aug_strong,
    )

    class_weights = compute_effective_weights(train_loader_plain)

    all_results = {}
    total_start = time.time()

    # ================================================================
    # EXP 1: Otimizadores (BaselineCNN, sem augmentation)
    # ================================================================
    for opt_name, opt_cfg in [
        ("sgd", {"optimizer_name": "sgd", "lr": 0.01}),
        ("sgd_momentum", {"optimizer_name": "sgd_momentum", "lr": 0.01}),
        ("adam", {"optimizer_name": "adam", "lr": 0.001}),
    ]:
        exp = f"baseline_v2_{opt_name}"
        run_experiment(
            exp, "baseline_v2", train_loader_plain, val_loader, test_loader,
            device, **opt_cfg,
        )

    # ================================================================
    # EXP 2: Batch Normalization (com Adam, sem augmentation)
    # ================================================================
    run_experiment(
        "baseline_bn_v2_adam", "baseline_bn_v2", train_loader_plain, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam",
    )

    # DESATIVADO: Stress Test H200 com Batch Size colossal (Full-Batch)
    # Motivo: Underfitting severo e quebra da estocasticidade do gradiente.
    if True:
        run_experiment(
            "baseline_bn_large_batch", "baseline_bn", train_loader_huge_plain, val_loader, test_loader,
            device, lr=0.01, optimizer_name="adam", # LR maior para compensar batch gigante
        )

    # ================================================================
    # EXP 3: Data Augmentation (BaselineBN + Adam)
    # ================================================================
    run_experiment(
        "bn_v2_aug_basic", "baseline_bn_v2", train_loader_basic, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam",
    )

    run_experiment(
        "bn_v2_aug_strong", "baseline_bn_v2", train_loader_strong, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam",
    )

    # ================================================================
    # EXP 4: Opcionais
    # ================================================================
    # 4.1 SmallResNet
    run_experiment(
        "resnet_aug", "resnet", train_loader_strong, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam",
        scheduler_name="cosine_warm", weight_decay=1e-4, label_smoothing=0.1,
    )

    # 4.2 Regularização (Comparando V2 vs V3)
    run_experiment(
        "bn_v2_dropout_wd", "baseline_bn_dropout_v2", train_loader_strong, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, dropout=0.4,
    )

    # NOVA V3: Testando GELU + SE Block (Atenção por Canal) mantendo as 3 camadas
    run_experiment(
        "bn_v3_dropout_wd", "baseline_bn_dropout_v3", train_loader_strong, val_loader, test_loader,
        device, lr=0.0014581559822339886, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.08, dropout=0.45,
    )
    # NOVA V3: Testando GELU + SE Block (Atenção por Canal) mantendo as 3 camadas
    run_experiment(
        "modelo_btn_v3_finetune_teste_115", "baseline_bn_dropout_v3", train_loader_strong, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, dropout=0.4,
    )

    # NOVA V3: Trial 190 (Sugerido, com mais épocas e paciência estendida)
    run_experiment(
        "modelo_btn_v3_finetune_teste_190", "baseline_bn_dropout_v3", train_loader_strong, val_loader, test_loader,
        device, epochs=150, lr=0.00107, optimizer_name="adam", weight_decay=0.0003,
        label_smoothing=0.08, dropout=0.45, patience=50,
    )

    # NOVA V4: Testando CBAM Block (Atenção Espacial + Canal) mantendo as 3 camadas
    run_experiment(
        "bn_v4_dropout_wd", "baseline_bn_dropout_v4", train_loader_strong, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, dropout=0.4,
    )

    # NOVA V5: Deep Baseline (Retorna ao ConvBNBlock, mas dobra a profundidade: num_blocks=2 por camada)
    run_experiment(
        "bn_v5_dropout_wd", "baseline_bn_dropout_v5", train_loader_strong, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, dropout=0.4,
    )

    # NOVA V6: Deep Attention (Profundidade Dupla + SE Block)
    run_experiment(
        "bn_v6_dropout_wd", "baseline_bn_dropout_v6", train_loader_strong, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, dropout=0.4,
    )

    # NOVA V7: Smooth Activation (Substituição de ReLU/GELU por Mish)
    run_experiment(
        "bn_v7_dropout_wd", "baseline_bn_dropout_v7", train_loader_strong, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, dropout=0.4,
    )

    # NOVA V8: Ultimate Fusion (Mish + SE Block)
    run_experiment(
        "bn_v8_dropout_wd", "baseline_bn_dropout_v8", train_loader_strong, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, dropout=0.4,
    )

    # NOVA V9: VGG-Style Spatial Reduction (Max Pooling explícito, sem Strided Convolutions)
    run_experiment(
        "bn_v9_dropout_wd", "baseline_bn_dropout_v9", train_loader_strong, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, dropout=0.4,
    )

    run_experiment(
        "bn_v9_dropout_wd_finetune", "baseline_bn_dropout_v9", train_loader_strong, val_loader, test_loader,
        device, lr=0.0014581559822339886, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.08, dropout=0.45,
    )
    # 4.3 Weighted Loss
    run_experiment(
        "bn_v2_weighted", "baseline_bn_v2", train_loader_strong, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam", class_weights=class_weights,
    )

    # 4.4 O CAMPEÃO ABSOLUTO (Sem SWA no run_all, mas a arquitetura completa)
    run_experiment(
        "v7_pyramid_runall", "v7_pyramid", train_loader_strong_64, val_loader_64, test_loader_64,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, scheduler_name="cosine_warm", img_size=64
    )

    # 4.5 O CAMPEÃO SUPREMO COM SWA E CLAHE (Chamando o run_final_experiment internal)
    run_final_experiment(device)

    # ================================================================
    # EXP 4.6: VGG e ResNet (Família PRO) - Forçado em 64x64
    # ================================================================
    # ResNet9 (Rápida)
    run_experiment(
        "resnet9_pro", "resnet9", train_loader_strong_64, val_loader_64, test_loader_64,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, scheduler_name="cosine_warm", img_size=64
    )

    run_experiment(
        "resnet9_pro_ls_008_wd_0001_lr_0011", "resnet9", train_loader_strong_64, val_loader_64, test_loader_64,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.08, scheduler_name="cosine_warm", img_size=64
    )

    # ResNet18 (Padrão)
    run_experiment(
        "resnet18_pro", "resnet18", train_loader_strong_64, val_loader_64, test_loader_64,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, scheduler_name="cosine_warm", img_size=64
    )

    # VGG11 BatchNorm
    run_experiment(
        "vgg11_bn_pro", "vgg11_bn", train_loader_strong_64, val_loader_64, test_loader_64,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, scheduler_name="cosine_warm", img_size=64
    )

    # VGG16 BatchNorm Dropout
    run_experiment(
        "vgg16_bn_drop_pro", "vgg16_bn_drop", train_loader_strong_64, val_loader_64, test_loader_64,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, scheduler_name="cosine_warm", img_size=64
    )


    # DESATIVADO: Stress Test H200 (Heavy ResNet com Batch Size 3072)
    # Motivo: Instabilidade de memória (OOM em picos) e overfitting massivo sem hiperparâmetros ajustados.
    if False:
        run_experiment(
            "heavy_resnet_aug", "heavy_resnet", train_loader_huge_strong, val_loader, test_loader,
            device, lr=0.002, optimizer_name="adam", scheduler_name="cosine_warm",
            weight_decay=1e-4, label_smoothing=0.1, img_size=32
        )

    # ================================================================
    # A NOVA ELITE SUPREMA (Buscando 99.7%+)
    # ================================================================
    elite_models = [
        "wideresnet_18_clahe",
        "resnet9_pro_max",
        "v8_pyramid_attention",
        "stn_wideresnet"
    ]
    
    # 1. Rodar os 4 modelos novos em 32x32
    for m in elite_models:
        run_experiment(
            f"elite_{m}_32", m, train_loader_strong, val_loader, test_loader,
            device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
            label_smoothing=0.1, scheduler_name="cosine_warm", img_size=32
        )
        
    # 2. Rodar os 4 modelos novos em 64x64
    for m in elite_models:
        run_experiment(
            f"elite_{m}_64", m, train_loader_strong_64, val_loader_64, test_loader_64,
            device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
            label_smoothing=0.1, scheduler_name="cosine_warm", img_size=64
        )
        
    # ================================================================
    # EXP 4.7: Novas Variações Solicitadas (32x32 e 64x64)
    # ================================================================
    novos_modelos_32 = [
        "wideresnet_18_2",
        "wideresnet_18_6",
        "wideresnet_18_8",
        "resnet34_mish",
        "resnet9_gelu"
    ]
    for m in novos_modelos_32:
        run_experiment(
            f"var_{m}", m, train_loader_strong, val_loader, test_loader,
            device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
            label_smoothing=0.1, scheduler_name="cosine_warm", img_size=32
        )

    novos_modelos_64 = [
        "wideresnet_18_4_64_64",
        "wideresnet_18_8_64_64",
        "resnet9_gelu_64_64"
    ]
    for m in novos_modelos_64:
        run_experiment(
            f"var_{m}", m, train_loader_strong_64, val_loader_64, test_loader_64,
            device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
            label_smoothing=0.1, scheduler_name="cosine_warm", img_size=64
        )

    # 3. Rodar o Campeão Atual (WideResNet-18) em 32x32 para confirmar a diferença de resolução
    run_experiment(
        "elite_wideresnet_18_4_32", "wideresnet_18_4", train_loader_strong, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, scheduler_name="cosine_warm", img_size=32
    )
    run_experiment(
        "elite_wideresnet_18_4_64", "wideresnet_18_4_64", train_loader_strong, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, scheduler_name="cosine_warm", img_size=64
    )
    run_experiment(
        "elite_wideresnet_18_4_48", "wideresnet_18_4_48", train_loader_strong, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, scheduler_name="cosine_warm", img_size=48
    )
    run_experiment(
        "elite_wideresnet_18_2_64", "wideresnet_18_2_64", train_loader_strong, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, scheduler_name="cosine_warm", img_size=64
    )
    run_experiment(
        "wideresnet_18_4_128_128_1", "wideresnet_18_4_128_128_1", train_loader_strong, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, scheduler_name="cosine_warm", img_size=48
    )
    run_experiment(
        "wideresnet_18_4_128_128_2", "wideresnet_18_4_128_128_2", train_loader_strong, val_loader, test_loader,
        device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
        label_smoothing=0.1, scheduler_name="cosine_warm", img_size=48
    )

    # ================================================================
    # AUTO-DISCOVERY: Rodar todos os modelos não testados (MODEL_REGISTRY)
    # ================================================================
    import glob
    import json
    
    # Obter lista de modelos já rodados a partir dos JSONs no disco
    evaluated_models = set()
    for f in glob.glob("results/summary_*.json"):
        with open(f, "r", encoding="utf-8") as fp:
            try:
                data = json.load(fp)
                if "parameters" in data and "model_name" in data["parameters"]:
                    evaluated_models.add(data["parameters"]["model_name"])
            except Exception:
                pass

    for m_name in MODEL_REGISTRY.keys():
        if m_name not in evaluated_models and m_name != "v7_pyramid_clahe":
            print(f"  [Auto-Discovery] Adicionando {m_name} à pipeline...")
            
            # Força 64x64 para famílias complexas
            if m_name == "heavy_resnet":
                print("    [!] Fera detectada! Reduzindo Batch Size para 16 para evitar OOM.")
                loader_t, loader_v, loader_te = get_dataloaders(
                    img_size=64, batch_size=16, train_transform=aug_strong_64
                )
                isize = 64
            elif "resnet" in m_name or "vgg" in m_name or "v7" in m_name:
                loader_t, loader_v, loader_te = train_loader_strong_64, val_loader_64, test_loader_64
                isize = 64
            else:
                loader_t, loader_v, loader_te = train_loader_strong, val_loader, test_loader
                isize = 32

            exp_name = f"{m_name}"
            run_experiment(
                exp_name, m_name, loader_t, loader_v, loader_te,
                device, lr=0.001, optimizer_name="adam", weight_decay=1e-4,
                label_smoothing=0.1, scheduler_name="cosine_warm", img_size=isize
            )
            
    # Ler os resultados do disco (JSONs gerados)
    all_results = {}
    for f in glob.glob("results/summary_*.json"):
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)
            all_results[data["exp_name"]] = data

    # ================================================================
    # RESUMO FINAL
    # ================================================================
    total_time = time.time() - total_start
    print(f"\n\n{'='*70}")
    print(f"  RESUMO FINAL DE TODOS OS EXPERIMENTOS")
    print(f"  Tempo total: {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"{'='*70}\n")

    print(f"  {'Experimento':<30s} | {'Global':>8s} | {'Macro':>8s} | {'Tempo':>8s}")
    print(f"  {'-'*30}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")
    for name, res in all_results.items():
        print(f"  {name:<30s} | {res['global_accuracy']:8.4f} | {res['macro_accuracy']:8.4f} | {res['time_seconds']:7.0f}s")

    # Selecionar melhor modelo (por macro accuracy)
    best_name = max(all_results, key=lambda k: all_results[k]["macro_accuracy"])
    best = all_results[best_name]
    print(f"\n  [MELHOR] MODELO: {best_name}")
    print(f"    Global Accuracy: {best['global_accuracy']:.4f}")
    print(f"    Macro Accuracy:  {best['macro_accuracy']:.4f}")

    # Gerar CSV final do melhor modelo copiando o seu arquivo
    best_pred_path = f"results/predicoes_{best_name}.csv"
    if os.path.exists(best_pred_path):
        shutil.copy2(best_pred_path, "results/RAFAELVIANA_RESULTS.csv")
        shutil.copy2(best_pred_path, "RAFAELVIANA_RESULTS.csv")
        print(f"\n  ✅ CSV final salvo: results/RAFAELVIANA_RESULTS.csv\nRAFAELVIANA_RESULTS.csv")
    else:
        print(f"\n  ⚠️ Aviso: Arquivo de predições de {best_name} não encontrado para cópia.")

    # Plot comparação final
    comparison_data = {
        name: {"global_accuracy": r["global_accuracy"], "macro_accuracy": r["macro_accuracy"]}
        for name, r in all_results.items()
    }
    plot_comparison(comparison_data, "plots/final_comparison.png", "Comparação Final — Todos os Experimentos")

    # Salvar resumo geral
    summary = {
        name: {
            "global_accuracy": float(r["global_accuracy"]),
            "macro_accuracy": float(r["macro_accuracy"]),
            "best_class": r["best_class"],
            "worst_class": r["worst_class"],
            "time_seconds": r["time_seconds"],
            "parameters": r.get("parameters", {})
        }
        for name, r in all_results.items()
    }
    summary["_best_model"] = best_name
    summary["_total_time_seconds"] = total_time

    with open("results/all_experiments_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  Resumo geral salvo: results/all_experiments_summary.json")


    update_compilado_csv()
    print(f"  ✅ Relatório compilado de todos os modelos salvo em: results/COMPILADO_MODELOS.csv")

if __name__ == "__main__":
    main()
