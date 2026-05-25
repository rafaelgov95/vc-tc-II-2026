#!/usr/bin/env python3
"""Utilitários de treino, avaliação, métricas e visualização para GTSRB."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.gtsrb import NUM_CLASSES, GTSRB_CLASSES

# Tenta importar matplotlib — falha silenciosa se não disponível
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ======================================================================
# Training
# ======================================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Treina 1 época. Retorna (loss_media, acuracia)."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


# ======================================================================
# Evaluation
# ======================================================================

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Avalia modelo. Retorna (loss, acc_global, all_preds, all_labels)."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        preds = outputs.argmax(dim=1)
        total_loss += loss.item() * images.size(0)
        correct += (preds == labels).sum().item()
        total += images.size(0)

        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    return total_loss / total, correct / total, all_preds, all_labels


@torch.no_grad()
def get_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> torch.Tensor:
    """Gera predições no test set (para save_predictions)."""
    model.eval()
    all_preds = []
    for images, _ in loader:
        outputs = model(images.to(device))
        all_preds.append(outputs.argmax(dim=1).cpu())
    return torch.cat(all_preds)


# ======================================================================
# Metrics
# ======================================================================

def compute_class_accuracy(preds: np.ndarray, labels: np.ndarray) -> dict:
    """Calcula acurácia por classe, macro accuracy, melhor/pior classe."""
    class_acc = {}
    for c in range(NUM_CLASSES):
        mask = labels == c
        if mask.sum() > 0:
            class_acc[c] = (preds[mask] == c).mean()
        else:
            class_acc[c] = float("nan")

    macro_acc = np.nanmean(list(class_acc.values()))
    best_class = max(class_acc, key=class_acc.get)
    worst_class = min(class_acc, key=lambda k: class_acc[k] if not np.isnan(class_acc[k]) else 1.0)

    top5 = sorted(class_acc.items(), key=lambda x: x[1], reverse=True)[:5]
    bottom5 = sorted(class_acc.items(), key=lambda x: x[1] if not np.isnan(x[1]) else 1.0)[:5]

    return {
        "class_accuracy": class_acc,
        "macro_accuracy": float(macro_acc),
        "best_class": (best_class, GTSRB_CLASSES[best_class], float(class_acc[best_class])),
        "worst_class": (worst_class, GTSRB_CLASSES[worst_class], float(class_acc[worst_class])),
        "top5": [(c, GTSRB_CLASSES[c], float(a)) for c, a in top5],
        "bottom5": [(c, GTSRB_CLASSES[c], float(a)) for c, a in bottom5],
    }


def confusion_matrix(preds: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Calcula matriz de confusão NxN."""
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for true, pred in zip(labels, preds):
        cm[true, pred] += 1
    return cm


def print_metrics(metrics: dict, title: str = "") -> None:
    """Imprime métricas formatadas no console."""
    if title:
        print(f"\n{'='*60}")
        print(f"  {title}")
        print(f"{'='*60}")

    print(f"  Macro Accuracy:  {metrics['macro_accuracy']:.4f}")
    best_id, best_name, best_acc = metrics["best_class"]
    worst_id, worst_name, worst_acc = metrics["worst_class"]
    print(f"  Melhor classe:   [{best_id}] {best_name} ({best_acc:.4f})")
    print(f"  Pior classe:     [{worst_id}] {worst_name} ({worst_acc:.4f})")

    print("\n  Top 5 classes:")
    for c, name, acc in metrics["top5"]:
        print(f"    [{c:2d}] {name:<35s} {acc:.4f}")

    print("\n  Bottom 5 classes:")
    for c, name, acc in metrics["bottom5"]:
        print(f"    [{c:2d}] {name:<35s} {acc:.4f}")


# ======================================================================
# Plotting
# ======================================================================

def plot_training_curves(
    history: dict,
    save_path: str,
    title: str = "Training Curves",
) -> None:
    """Plota curvas de loss e acurácia (treino + validação)."""
    if not HAS_MPL:
        print("[WARN] matplotlib não disponível, pulando plot.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], "b-", label="Train Loss", linewidth=2)
    ax1.plot(epochs, history["val_loss"], "r-", label="Val Loss", linewidth=2)
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss por Época")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_acc"], "b-", label="Train Acc", linewidth=2)
    ax2.plot(epochs, history["val_acc"], "r-", label="Val Acc", linewidth=2)
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Acurácia")
    ax2.set_title("Acurácia por Época")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot salvo: {save_path}")


def plot_confusion_matrix(
    cm: np.ndarray,
    save_path: str,
    title: str = "Confusion Matrix",
) -> None:
    """Plota matriz de confusão com heatmap."""
    if not HAS_MPL:
        return

    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, shrink=0.8)

    ax.set_xlabel("Classe Predita", fontsize=12)
    ax.set_ylabel("Classe Real", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    tick_marks = np.arange(NUM_CLASSES)
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(tick_marks, fontsize=6)
    ax.set_yticklabels(tick_marks, fontsize=6)

    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot salvo: {save_path}")


def plot_class_accuracy(
    class_acc: dict,
    save_path: str,
    title: str = "Acurácia por Classe",
) -> None:
    """Barplot horizontal de acurácia por classe."""
    if not HAS_MPL:
        return

    classes = sorted(class_acc.keys())
    accs = [class_acc[c] for c in classes]
    names = [f"[{c}] {GTSRB_CLASSES[c][:25]}" for c in classes]
    colors = ["#e74c3c" if a < 0.7 else "#f39c12" if a < 0.9 else "#2ecc71" for a in accs]

    fig, ax = plt.subplots(figsize=(12, 16))
    bars = ax.barh(names, accs, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Acurácia", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim(0, 1.05)
    ax.axvline(x=0.9, color="gray", linestyle="--", alpha=0.5, label="90%")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{acc:.2f}", va="center", fontsize=7)

    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot salvo: {save_path}")


def plot_comparison(
    results: dict[str, dict],
    save_path: str,
    title: str = "Comparação de Experimentos",
) -> None:
    """Barplot comparando acurácia global e macro accuracy entre experimentos."""
    if not HAS_MPL:
        return

    names = list(results.keys())
    global_accs = [results[n]["global_accuracy"] for n in names]
    macro_accs = [results[n]["macro_accuracy"] for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(10, len(names) * 2), 6))
    bars1 = ax.bar(x - width / 2, global_accs, width, label="Acurácia Global", color="#3498db")
    bars2 = ax.bar(x + width / 2, macro_accs, width, label="Macro Accuracy", color="#e67e22")

    ax.set_ylabel("Acurácia")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", fontsize=8)

    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot salvo: {save_path}")


# ======================================================================
# Full Training Pipeline
# ======================================================================

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 10000,
    lr: float = 0.001,
    optimizer_name: str = "adam",
    weight_decay: float = 0.0,
    class_weights: Optional[torch.Tensor] = None,
    scheduler_name: str = "plateau",
    experiment_name: str = "experiment",
    save_dir: str = "checkpoints",
    patience: int = 15,
    label_smoothing: float = 0.0,
) -> tuple[nn.Module, dict]:
    """Pipeline completo de treino com logging.

    Retorna (modelo treinado com melhor val_acc, history dict).
    """
    model.to(device)

    # Criterion
    if class_weights is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    # Optimizer
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "sgd_momentum":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    elif optimizer_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Optimizer desconhecido: {optimizer_name}")

    # Scheduler
    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif scheduler_name == "cosine_warm":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
    elif scheduler_name == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    elif scheduler_name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    else:
        scheduler = None

    # History
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_macro = 0.0
    best_val_loss = float("inf")
    epochs_no_improve = 0
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    best_model_path = save_path / f"{experiment_name}_best.pth"

    print(f"\n{'='*60}")
    print(f"  Treinando: {experiment_name}")
    print(f"  Optimizer: {optimizer_name} | LR: {lr} | Epochs: {epochs}")
    print(f"  Device: {device}")
    print(f"{'='*60}\n")

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_preds, val_labels = evaluate(model, val_loader, criterion, device)
        val_metrics = compute_class_accuracy(val_preds, val_labels)
        val_macro = val_metrics["macro_accuracy"]

        if scheduler_name == "plateau":
            scheduler.step(val_macro)
        elif scheduler:
            scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - t0
        lr_current = optimizer.param_groups[0]["lr"]
        print(
            f"  Epoch {epoch:3d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} Macro: {val_macro:.4f} | "
            f"LR: {lr_current:.6f} | "
            f"{elapsed:.1f}s"
        )

        if val_macro > best_val_macro or (val_macro == best_val_macro and val_loss < best_val_loss):
            best_val_macro = val_macro
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  [OK] Melhor modelo salvo (macro_acc={val_macro:.4f}, val_loss={val_loss:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\n  [!] Early stopping acionado na época {epoch} (Sem melhora por {patience} épocas).")
                break

    # Carrega melhor modelo
    model.load_state_dict(torch.load(best_model_path, weights_only=True))
    print(f"\n  Treino finalizado. Melhor macro_acc: {best_val_macro:.4f}")

    # Métricas finais na validação
    _, _, val_preds, val_labels = evaluate(model, val_loader, criterion, device)
    metrics = compute_class_accuracy(val_preds, val_labels)
    print_metrics(metrics, f"Métricas de Validação — {experiment_name}")

    return model, history


# ======================================================================
# Compute class weights for imbalanced data
# ======================================================================

def compute_class_weights_from_loader(loader: DataLoader) -> torch.Tensor:
    """Calcula pesos inversamente proporcionais à frequência de cada classe."""
    counts = torch.zeros(NUM_CLASSES)
    for _, labels in loader:
        for label in labels:
            counts[label.item()] += 1
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * NUM_CLASSES  # normaliza
    return weights


def compute_effective_weights(loader: DataLoader, beta: float = 0.999) -> torch.Tensor:
    """Calcula pesos via Effective Number of Samples (Cui et al., CVPR 2019).

    Produz pesos mais suaves que 1/frequência, evitando instabilidade
    em classes extremamente raras.
    """
    counts = torch.zeros(NUM_CLASSES)
    for _, labels in loader:
        for label in labels:
            counts[label.item()] += 1
    effective_num = 1.0 - torch.pow(torch.tensor(beta), counts)
    effective_num = torch.clamp(effective_num, min=1e-6)
    weights = (1.0 - beta) / effective_num
    weights = weights / weights.sum() * NUM_CLASSES
    return weights


# ======================================================================
# Save results summary
# ======================================================================

def save_experiment_results(
    experiment_name: str,
    history: dict,
    val_metrics: dict,
    test_acc: float,
    save_dir: str = "results",
) -> None:
    """Salva JSON com resumo do experimento."""
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    filepath = Path(save_dir) / f"{experiment_name}_summary.json"

    summary = {
        "experiment": experiment_name,
        "best_val_acc": max(history["val_acc"]),
        "final_train_acc": history["train_acc"][-1],
        "final_val_acc": history["val_acc"][-1],
        "test_accuracy": test_acc,
        "macro_accuracy": val_metrics["macro_accuracy"],
        "best_class": val_metrics["best_class"],
        "worst_class": val_metrics["worst_class"],
        "epochs_trained": len(history["train_loss"]),
    }

    with open(filepath, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  Resumo salvo: {filepath}")
