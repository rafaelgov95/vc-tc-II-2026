#!/usr/bin/env python3
"""Arquiteturas de CNNs para classificação GTSRB.

Todas treinadas do zero — sem pesos pré-treinados.

Segue o padrão modular de blocos convolucionais (BasicBlock)
conforme referência da ResNet (He et al., 2016), adaptado para
imagens de entrada 32×32 do dataset GTSRB (43 classes).

Hierarquia de blocos:
    ConvBlock     — Bloco simples sem BN nem skip connection
    ConvBNBlock   — Bloco com BatchNorm, sem skip connection
    BasicBlock    — Bloco residual completo (BN + skip connection)
"""

import torch
import torch.nn as nn

import cv2
import numpy as np

from src.gtsrb import NUM_CLASSES

import torch.nn.functional as F


# ======================================================================
# Inicialização de Pesos
# ======================================================================

def _init_weights(model: nn.Module) -> None:
    """Inicialização Kaiming (Conv) + Xavier (Linear) + constantes (BN).

    Referência: He et al., "Delving Deep into Rectifiers", 2015.
    """
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


# ======================================================================
# Building Blocks
# ======================================================================

class ConvBlock(nn.Module):
    """Bloco convolucional simples (sem BN, sem skip connection).

    Duas convoluções 3×3 com ReLU entre elas.
    Quando stride > 1, a primeira convolução reduz a resolução espacial.

        Conv2d(in→out, stride) → ReLU → Conv2d(out→out) → ReLU
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1)

    def forward(self, x):
        out = self.relu(self.conv1(x))
        out = self.relu(self.conv2(out))
        return out


class ConvBNBlock(nn.Module):
    """Bloco convolucional com Batch Normalization (sem skip connection).

    Duas convoluções 3×3 com BN→ReLU após cada uma.
    Segue o padrão Conv→BN→ReLU do BasicBlock original.

        Conv2d → BN → ReLU → Conv2d → BN → ReLU
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        return out


class SEBlock(nn.Module):
    """Squeeze-and-Excitation (SE) Block.
    Adiciona um mecanismo de atenção por canal (Channel Attention) recalibrando dinamicamente
    as features map, ajudando a rede a focar no que importa sem adicionar profundidade.
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class CBAMBlock(nn.Module):
    """Convolutional Block Attention Module (CBAM).
    Adiciona Atenção por Canal E Atenção Espacial, melhorando a extração 
    de features tanto "o que" olhar (canais) quanto "onde" olhar (espacial).
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        # Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        self.sigmoid_channel = nn.Sigmoid()
        
        # Spatial Attention
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid_spatial = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        # Channel Attention
        avg_out = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)
        max_out = self.fc(self.max_pool(x).view(b, c)).view(b, c, 1, 1)
        channel_attn = self.sigmoid_channel(avg_out + max_out)
        x = x * channel_attn.expand_as(x)
        
        # Spatial Attention
        avg_out_spatial = torch.mean(x, dim=1, keepdim=True)
        max_out_spatial, _ = torch.max(x, dim=1, keepdim=True)
        spatial_attn = torch.cat([avg_out_spatial, max_out_spatial], dim=1)
        spatial_attn = self.sigmoid_spatial(self.conv_spatial(spatial_attn))
        x = x * spatial_attn
        return x


class ConvBNSEBlock(nn.Module):
    """Bloco convolucional otimizado (V3) com Batch Normalization, GELU e SE Block.
    Mantém a mesma contagem macro de estágios (restrição do professor) mas moderniza a filtragem.
    """
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.gelu = nn.GELU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SEBlock(out_channels)

    def forward(self, x):
        out = self.gelu(self.bn1(self.conv1(x)))
        out = self.gelu(self.bn2(self.conv2(out)))
        out = self.se(out)
        return out


class ConvBNCBAMBlock(nn.Module):
    """Bloco convolucional otimizado (V4) com Batch Normalization, GELU e CBAM Block.
    Atenção Espacial e de Canal conjunta.
    """
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.gelu = nn.GELU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.cbam = CBAMBlock(out_channels)

    def forward(self, x):
        out = self.gelu(self.bn1(self.conv1(x)))
        out = self.gelu(self.bn2(self.conv2(out)))
        out = self.cbam(out)
        return out


class ConvBNMishBlock(nn.Module):
    """Bloco convolucional otimizado (V7) com Batch Normalization e ativação Mish.
    Foca no fluxo suave de gradientes sem mecanismos de atenção, retornando 
    à estabilidade matemática para quebrar o teto de vidro.
    """
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.mish = nn.Mish(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        out = self.mish(self.bn1(self.conv1(x)))
        out = self.mish(self.bn2(self.conv2(out)))
        return out


class ConvBNSEMishBlock(nn.Module):
    """Bloco convolucional The Ultimate Fusion (V8).
    Combina a Ativação Mish (fluxo de gradiente otimizado) com o Squeeze-and-Excitation
    (Atenção por Canal). Substitui o GELU/ReLU pelo Mish dentro do bloco e mantém o num_blocks=1.
    """
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.mish = nn.Mish(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SEBlock(out_channels)

    def forward(self, x):
        out = self.mish(self.bn1(self.conv1(x)))
        out = self.mish(self.bn2(self.conv2(out)))
        out = self.se(out)
        return out


class BasicBlock(nn.Module):
    """Bloco residual básico com skip connection (padrão ResNet).

    Duas convoluções 3×3 com BN. A entrada é somada à saída
    via skip connection (conexão residual). Quando as dimensões
    mudam (stride > 1 ou canais diferentes), um downsample 1×1
    ajusta a identidade.

        out = BN(Conv(ReLU(BN(Conv(x))))) + downsample(x)
        out = ReLU(out)

    Referência: He et al., "Deep Residual Learning", CVPR 2016.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 stride: int = 1, downsample: nn.Module | None = None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


# ======================================================================
# Layer Factory
# ======================================================================

def make_layer(block_cls, in_channels: int, out_channels: int,
               num_blocks: int, stride: int = 1) -> nn.Sequential:
    """Empilha blocos convolucionais em sequência.

    O primeiro bloco pode ter stride > 1 para reduzir resolução.
    Para BasicBlock, cria downsample automático quando necessário.
    Blocos subsequentes mantêm stride=1 e mesmos canais.
    """
    layers = []

    if block_cls is BasicBlock:
        downsample = None
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        layers.append(BasicBlock(in_channels, out_channels, stride, downsample))
    else:
        layers.append(block_cls(in_channels, out_channels, stride=stride))

    for _ in range(1, num_blocks):
        layers.append(block_cls(out_channels, out_channels))

    return nn.Sequential(*layers)


# ======================================================================
# BaselineCNN (v1: Original 32 canais) e (v2: Alargada 64 canais)
# ======================================================================

class BaselineCNN_v1(nn.Module):
    """CNN baseline v1: 3 estágios convolucionais (32→64→128)."""
    def __init__(self, img_size: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.layer1 = make_layer(ConvBlock, 32, 32, num_blocks=1)
        self.layer2 = make_layer(ConvBlock, 32, 64, num_blocks=1, stride=2)
        self.layer3 = make_layer(ConvBlock, 64, 128, num_blocks=1, stride=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, NUM_CLASSES),
        )
        _init_weights(self)

    def forward(self, x):
        return self.head(self.layer3(self.layer2(self.layer1(self.stem(x)))))

class BaselineCNN_v2(nn.Module):
    """CNN baseline v2: Alargada (Widening) mantendo 3 estágios (64→128→256)."""
    def __init__(self, img_size: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.layer1 = make_layer(ConvBlock, 64, 64, num_blocks=1)
        self.layer2 = make_layer(ConvBlock, 64, 128, num_blocks=1, stride=2)
        self.layer3 = make_layer(ConvBlock, 128, 256, num_blocks=1, stride=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, NUM_CLASSES),
        )
        _init_weights(self)

    def forward(self, x):
        return self.head(self.layer3(self.layer2(self.layer1(self.stem(x)))))


# ======================================================================
# BaselineBN (v1: 32 canais) e (v2: Alargada 64 canais)
# ======================================================================

class BaselineBN_v1(nn.Module):
    """BaselineBN v1 (32→64→128)."""
    def __init__(self, img_size: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = make_layer(ConvBNBlock, 32, 32, num_blocks=1)
        self.layer2 = make_layer(ConvBNBlock, 32, 64, num_blocks=1, stride=2)
        self.layer3 = make_layer(ConvBNBlock, 64, 128, num_blocks=1, stride=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, NUM_CLASSES),
        )
        _init_weights(self)

    def forward(self, x):
        return self.head(self.layer3(self.layer2(self.layer1(self.stem(x)))))

class BaselineBN_v2(nn.Module):
    """BaselineBN v2: Alargada (64→128→256)."""
    def __init__(self, img_size: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.layer1 = make_layer(ConvBNBlock, 64, 64, num_blocks=1)
        self.layer2 = make_layer(ConvBNBlock, 64, 128, num_blocks=1, stride=2)
        self.layer3 = make_layer(ConvBNBlock, 128, 256, num_blocks=1, stride=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, NUM_CLASSES),
        )
        _init_weights(self)

    def forward(self, x):
        return self.head(self.layer3(self.layer2(self.layer1(self.stem(x)))))


# ======================================================================
# BaselineBNDropout (v1: 32 canais) e (v2: Alargada 64 canais)
# ======================================================================

class BaselineBNDropout_v1(nn.Module):
    """BaselineBNDropout v1 (32→64→128)."""
    def __init__(self, img_size: int = 32, dropout: float = 0.4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = make_layer(ConvBNBlock, 32, 32, num_blocks=1)
        self.drop1 = nn.Dropout2d(0.1)
        self.layer2 = make_layer(ConvBNBlock, 32, 64, num_blocks=1, stride=2)
        self.drop2 = nn.Dropout2d(0.15)
        self.layer3 = make_layer(ConvBNBlock, 64, 128, num_blocks=1, stride=2)
        self.drop3 = nn.Dropout2d(0.2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, NUM_CLASSES),
        )
        _init_weights(self)

    def forward(self, x):
        x = self.stem(x)
        x = self.drop1(self.layer1(x))
        x = self.drop2(self.layer2(x))
        x = self.drop3(self.layer3(x))
        return self.head(x)

class BaselineBNDropout_v2(nn.Module):
    """BaselineBNDropout v2: Alargada (64→128→256)."""
    def __init__(self, img_size: int = 32, dropout: float = 0.4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.layer1 = make_layer(ConvBNBlock, 64, 64, num_blocks=1)
        self.drop1 = nn.Dropout2d(0.1)
        self.layer2 = make_layer(ConvBNBlock, 64, 128, num_blocks=1, stride=2)
        self.drop2 = nn.Dropout2d(0.15)
        self.layer3 = make_layer(ConvBNBlock, 128, 256, num_blocks=1, stride=2)
        self.drop3 = nn.Dropout2d(0.2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, NUM_CLASSES),
        )
        _init_weights(self)

    def forward(self, x):
        x = self.stem(x)
        x = self.drop1(self.layer1(x))
        x = self.drop2(self.layer2(x))
        x = self.drop3(self.layer3(x))
        return self.head(x)

class BaselineBNDropout_v3(nn.Module):
    """BaselineBNDropout v3: Modernizada com GELU e Squeeze-and-Excitation (SE Block).
    Mantém as estritas 3 camadas (64→128→256) exigidas, porém melhora o fluxo de gradiente
    e a recalibração de features espaciais (channel attention).
    """
    def __init__(self, img_size: int = 32, dropout: float = 0.35):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.layer1 = make_layer(ConvBNSEBlock, 64, 64, num_blocks=1)
        self.drop1 = nn.Dropout2d(0.1)
        self.layer2 = make_layer(ConvBNSEBlock, 64, 128, num_blocks=1, stride=2)
        self.drop2 = nn.Dropout2d(0.15)
        self.layer3 = make_layer(ConvBNSEBlock, 128, 256, num_blocks=1, stride=2)
        self.drop3 = nn.Dropout2d(0.2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, NUM_CLASSES),
        )
        _init_weights(self)

    def forward(self, x):
        x = self.stem(x)
        x = self.drop1(self.layer1(x))
        x = self.drop2(self.layer2(x))
        x = self.drop3(self.layer3(x))
        return self.head(x)

class BaselineBNDropout_v4(nn.Module):
    """BaselineBNDropout v4: Otimização Extrema (Atenção Espacial e Canal via CBAM).
    Mantém as 3 camadas exatas do baseline. Resolve o "bottleneck" informacional da V3 
    adicionando atenção espacial para focar na placa de trânsito em si.
    """
    def __init__(self, img_size: int = 32, dropout: float = 0.4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.layer1 = make_layer(ConvBNCBAMBlock, 64, 64, num_blocks=1)
        self.drop1 = nn.Dropout2d(0.1)
        self.layer2 = make_layer(ConvBNCBAMBlock, 64, 128, num_blocks=1, stride=2)
        self.drop2 = nn.Dropout2d(0.15)
        self.layer3 = make_layer(ConvBNCBAMBlock, 128, 256, num_blocks=1, stride=2)
        self.drop3 = nn.Dropout2d(0.2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, NUM_CLASSES),
        )
        _init_weights(self)

    def forward(self, x):
        x = self.stem(x)
        x = self.drop1(self.layer1(x))
        x = self.drop2(self.layer2(x))
        x = self.drop3(self.layer3(x))
        return self.head(x)

class BaselineBNDropout_v5(nn.Module):
    """BaselineBNDropout v5: Deep Baseline (Profundidade Dupla).
    Mantém as estritas 3 camadas (64→128→256), mas empilha 2 blocos convolucionais
    (num_blocks=2) por camada em vez de 1. Retorna ao ConvBNBlock (ReLU) puro, focado apenas na extração hierárquica profunda, já que mecanismos de atenção (V3 e V4) geraram gargalos em imagens 32x32.
    """
    def __init__(self, img_size: int = 32, dropout: float = 0.4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.layer1 = make_layer(ConvBNBlock, 64, 64, num_blocks=2)
        self.drop1 = nn.Dropout2d(0.1)
        self.layer2 = make_layer(ConvBNBlock, 64, 128, num_blocks=2, stride=2)
        self.drop2 = nn.Dropout2d(0.15)
        self.layer3 = make_layer(ConvBNBlock, 128, 256, num_blocks=2, stride=2)
        self.drop3 = nn.Dropout2d(0.2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, NUM_CLASSES),
        )
        _init_weights(self)

    def forward(self, x):
        x = self.stem(x)
        x = self.drop1(self.layer1(x))
        x = self.drop2(self.layer2(x))
        x = self.drop3(self.layer3(x))
        return self.head(x)

class BaselineBNDropout_v6(nn.Module):
    """BaselineBNDropout v6: Deep Attention (Depth + Squeeze-and-Excitation).
    Funde a profundidade da V5 (num_blocks=2) com o bloco de atenção por canal da V3
    (ConvBNSEBlock), abandonando a atenção espacial da V4 que gerou gargalo.
    A rede agora é simultaneamente profunda e inteligente na ponderação de canais.
    """
    def __init__(self, img_size: int = 32, dropout: float = 0.4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.layer1 = make_layer(ConvBNSEBlock, 64, 64, num_blocks=2)
        self.drop1 = nn.Dropout2d(0.1)
        self.layer2 = make_layer(ConvBNSEBlock, 64, 128, num_blocks=2, stride=2)
        self.drop2 = nn.Dropout2d(0.15)
        self.layer3 = make_layer(ConvBNSEBlock, 128, 256, num_blocks=2, stride=2)
        self.drop3 = nn.Dropout2d(0.2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, NUM_CLASSES),
        )
        _init_weights(self)

    def forward(self, x):
        x = self.stem(x)
        x = self.drop1(self.layer1(x))
        x = self.drop2(self.layer2(x))
        x = self.drop3(self.layer3(x))
        return self.head(x)

class BaselineBNDropout_v7(nn.Module):
    """BaselineBNDropout v7: Smooth Activation (Mish).
    Remove os gargalos de atenção e profundidade excessiva, retornando
    à estrutura da V2 (num_blocks=1), mas trocando a ativação padrão
    pela função Mish, visando maximizar o fluxo de informação.
    """
    def __init__(self, img_size: int = 32, dropout: float = 0.4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Mish(inplace=True),
        )
        self.layer1 = make_layer(ConvBNMishBlock, 64, 64, num_blocks=1)
        self.drop1 = nn.Dropout2d(0.1)
        self.layer2 = make_layer(ConvBNMishBlock, 64, 128, num_blocks=1, stride=2)
        self.drop2 = nn.Dropout2d(0.15)
        self.layer3 = make_layer(ConvBNMishBlock, 128, 256, num_blocks=1, stride=2)
        self.drop3 = nn.Dropout2d(0.2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, NUM_CLASSES),
        )
        _init_weights(self)

    def forward(self, x):
        x = self.stem(x)
        x = self.drop1(self.layer1(x))
        x = self.drop2(self.layer2(x))
        x = self.drop3(self.layer3(x))
        return self.head(x)

class BaselineBNDropout_v8(nn.Module):
    """BaselineBNDropout v8: The Ultimate Fusion (Mish + SE Block).
    Testa se a união da ativação não-monotônica (Mish) com a Atenção por Canal (SE)
    é capaz de romper a barreira matemática dos 99.2% de acurácia global com 3 blocos.
    """
    def __init__(self, img_size: int = 32, dropout: float = 0.4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Mish(inplace=True),
        )
        self.layer1 = make_layer(ConvBNSEMishBlock, 64, 64, num_blocks=1)
        self.drop1 = nn.Dropout2d(0.1)
        self.layer2 = make_layer(ConvBNSEMishBlock, 64, 128, num_blocks=1, stride=2)
        self.drop2 = nn.Dropout2d(0.15)
        self.layer3 = make_layer(ConvBNSEMishBlock, 128, 256, num_blocks=1, stride=2)
        self.drop3 = nn.Dropout2d(0.2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, NUM_CLASSES),
        )
        _init_weights(self)

    def forward(self, x):
        x = self.stem(x)
        x = self.drop1(self.layer1(x))
        x = self.drop2(self.layer2(x))
        x = self.drop3(self.layer3(x))
        return self.head(x)

class BaselineBNDropout_v9(nn.Module):
    """BaselineBNDropout v9: VGG-Style Spatial Reduction (Max Pooling).
    Abandona a redução espacial via Strided Convolutions (estilo ResNet).
    Todas as convoluções usam stride=1 para não perderem resolução, e a redução 
    (32->16->8) é feita forçadamente por MaxPool2d, retendo os maiores picos de ativação.
    Usa o bloco campeão da V3 (ConvBNSEBlock com GELU e SE).
    """
    def __init__(self, img_size: int = 32, dropout: float = 0.4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.layer1 = make_layer(ConvBNSEBlock, 64, 64, num_blocks=1, stride=1)
        self.drop1 = nn.Dropout2d(0.1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.layer2 = make_layer(ConvBNSEBlock, 64, 128, num_blocks=1, stride=1)
        self.drop2 = nn.Dropout2d(0.15)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.layer3 = make_layer(ConvBNSEBlock, 128, 256, num_blocks=1, stride=1)
        self.drop3 = nn.Dropout2d(0.2)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, NUM_CLASSES),
        )
        _init_weights(self)

    def forward(self, x):
        x = self.stem(x)
        x = self.pool1(self.drop1(self.layer1(x)))
        x = self.pool2(self.drop2(self.layer2(x)))
        x = self.drop3(self.layer3(x))
        return self.head(x)


# ======================================================================
# SmallResNet (Opcional — Blocos Residuais com skip connections)
# ======================================================================

class SmallResNet(nn.Module):
    """ResNet pequena com blocos residuais BasicBlock e skip connections.

    Adaptada para entrada 32×32 (sem MaxPool no stem, canais menores):
        Stem(3→32,BN) → [BasicBlock(32)]×2 → [BasicBlock(64),↓2]×2
        → [BasicBlock(128),↓2]×2 → AdaptiveAvgPool(1) → Linear(128→43)

    Total de 12 convoluções residuais + 1 stem = 13 camadas.
    Referência: He et al., "Deep Residual Learning", CVPR 2016.
    """

    def __init__(self, img_size: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = make_layer(BasicBlock, 32, 32, num_blocks=2)
        self.layer2 = make_layer(BasicBlock, 32, 64, num_blocks=2, stride=2)
        self.layer3 = make_layer(BasicBlock, 64, 128, num_blocks=2, stride=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, NUM_CLASSES),
        )
        _init_weights(self)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.head(x)
        return x


# ======================================================================
# HeavyResNet (Stress Test H200)
# ======================================================================

class HeavyResNet(nn.Module):
    """ResNet massiva projetada especificamente para testes de stress em GPUs 
    com muita VRAM (ex: Nvidia H200 120GB).

    Aumentamos drasticamente a largura dos canais (128->2048) e a profundidade.
    
    Stem(3→128,BN) 
    → [BasicBlock(256)]×3
    → [BasicBlock(512),↓2]×4 
    → [BasicBlock(1024),↓2]×6
    → [BasicBlock(2048),↓2]×3
    → AdaptiveAvgPool(1) → Linear(2048→43)
    """

    def __init__(self, img_size: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.layer1 = make_layer(BasicBlock, 128, 256, num_blocks=3)
        self.layer2 = make_layer(BasicBlock, 256, 512, num_blocks=4, stride=2)
        self.layer3 = make_layer(BasicBlock, 512, 1024, num_blocks=6, stride=2)
        self.layer4 = make_layer(BasicBlock, 1024, 2048, num_blocks=3, stride=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.5), # Dropout forte pois a rede é colossal
            nn.Linear(2048, NUM_CLASSES),
        )
        _init_weights(self)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.head(x)
        return x
# ======================================================================
# Blocos Copiados do models_pro_v7 (para uso no V7_Pyramid)
# ======================================================================

def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    return x * random_tensor

class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

class ResidualMishSEBlock(nn.Module):
    """O bloco campeão: Residual + Mish + SE + DropPath."""
    expansion = 1
    def __init__(self, in_c, out_c, stride=1, act_layer=None, dp_rate=0.0, **kwargs):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.se = SEBlock(out_c)
        self.drop_path = DropPath(dp_rate) if dp_rate > 0 else nn.Identity()
        self.act = nn.Mish(inplace=True)
        self.downsample = None
        if stride != 1 or in_c != out_c:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c)
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = self.drop_path(out) + identity
        return self.act(out)

class ResidualMishCBAMBlock(nn.Module):
    """Variante com CBAM (atenção espacial + canal) em vez de SE puro."""
    expansion = 1
    def __init__(self, in_c, out_c, stride=1, act_layer=None, dp_rate=0.0, **kwargs):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.cbam = CBAMBlock(out_c)
        self.drop_path = DropPath(dp_rate) if dp_rate > 0 else nn.Identity()
        self.act = nn.Mish(inplace=True)
        self.downsample = None
        if stride != 1 or in_c != out_c:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c)
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.cbam(out)
        out = self.drop_path(out) + identity
        return self.act(out)

def make_stage(block_cls, in_c, out_c, num_blocks, stride=1, dp_rates=None):
    """Constrói um estágio com N blocos e DropPath progressivo."""
    if dp_rates is None:
        dp_rates = [0.0] * num_blocks
    layers = [block_cls(in_c, out_c, stride=stride, dp_rate=dp_rates[0])]
    for i in range(1, num_blocks):
        layers.append(block_cls(out_c, out_c, dp_rate=dp_rates[i]))
    return nn.Sequential(*layers)

class STNBlock(nn.Module):
    def __init__(self, in_c=3):
        super().__init__()
        self.localization = nn.Sequential(
            nn.Conv2d(in_c, 8, kernel_size=7, padding=3),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
            nn.Conv2d(8, 10, kernel_size=5, padding=2),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True)
        )
        self.fc_loc = nn.Sequential(
            nn.Linear(10 * 16 * 16, 32),
            nn.ReLU(True),
            nn.Linear(32, 3 * 2)
        )
        # Init identity
        self.fc_loc[2].weight.data.zero_()
        self.fc_loc[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, x):
        xs = self.localization(x)
        xs = F.adaptive_avg_pool2d(xs, (16, 16))
        xs = xs.view(-1, 10 * 16 * 16)
        theta = self.fc_loc(xs).view(-1, 2, 3)
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        return F.grid_sample(x, grid, align_corners=False)


# ======================================================================
# V7_Pyramid (O Campeão Supremo extraído do models_pro_v7)
# ======================================================================

class V7_Pyramid(nn.Module):
    """Pyramid Attention: SE nos estágios iniciais, CBAM nos finais.
    Inspirado no pyramid_attention que fez 99.07% e atingiu 99.50% global.
    """
    def __init__(self, img_size: int = 32):
        super().__init__()
        self.stn = STNBlock(3)
        
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Mish(inplace=True)
        )
        
        dp_rates = [x.item() for x in torch.linspace(0, 0.2, 9)]
        
        # Estágios iniciais: SE puro (campo receptivo pequeno)
        self.stage1 = make_stage(ResidualMishSEBlock, 64, 64, 3, stride=1, dp_rates=dp_rates[0:3])
        self.stage2 = make_stage(ResidualMishSEBlock, 64, 128, 3, stride=2, dp_rates=dp_rates[3:6])
        
        # Estágio final: CBAM (atenção espacial para localizar a placa)
        self.stage3 = make_stage(ResidualMishCBAMBlock, 128, 256, 3, stride=2, dp_rates=dp_rates[6:9])
        
        # FPN
        self.fpn_pool = nn.AdaptiveAvgPool2d((8, 8))
        self.fpn_fusion = nn.Sequential(
            nn.Conv2d(448, 384, 1, bias=False),  # 64 + 128 + 256
            nn.BatchNorm2d(384),
            nn.Mish(inplace=True),
            nn.Conv2d(384, 384, 3, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.Mish(inplace=True)
        )
        
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.BatchNorm1d(384),
            nn.Dropout(0.4),
            nn.Linear(384, NUM_CLASSES)
        )
        _init_weights(self)
        self.stn.fc_loc[2].weight.data.zero_()
        self.stn.fc_loc[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, x):
        x = self.stn(x)
        x = self.stem(x)
        s1 = self.stage1(x)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        
        fpn = torch.cat([self.fpn_pool(s1), self.fpn_pool(s2), self.fpn_pool(s3)], dim=1)
        fused = self.fpn_fusion(fpn)
        features = self.gap(fused).flatten(1)
        return self.head(features)



# ======================================================================
# Registry para acesso por nome
# ======================================================================



# ======================================================================
# V7_Pyramid_CLAHE (O Campeão Supremo)
# ======================================================================

_MEAN = torch.tensor([0.3403, 0.3121, 0.3214]).view(1, 3, 1, 1)
_STD = torch.tensor([0.2724, 0.2608, 0.2669]).view(1, 3, 1, 1)

class CLAHEModule(nn.Module):
    """Aplica CLAHE como camada do modelo (sem gradientes)."""
    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        super().__init__()
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self.register_buffer('mean', _MEAN.clone())
        self.register_buffer('std', _STD.clone())

    @torch.no_grad()
    def forward(self, x):
        device = x.device
        x_denorm = x * self.std + self.mean
        x_denorm = (x_denorm * 255).clamp(0, 255).to(torch.uint8)

        batch_out = []
        for i in range(x_denorm.size(0)):
            img_np = x_denorm[i].permute(1, 2, 0).cpu().numpy()
            lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
            clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            img_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            t = torch.from_numpy(img_rgb.copy()).float().div_(255.0)
            batch_out.append(t.permute(2, 0, 1))

        result = torch.stack(batch_out).to(device)
        result = (result - self.mean) / self.std
        return result

class V7_Pyramid_CLAHE(nn.Module):
    def __init__(self, img_size: int = 32):
        super().__init__()
        self.clahe = CLAHEModule(clip_limit=2.0, tile_grid_size=(8, 8))
        self.stn = STNBlock(3)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Mish(inplace=True)
        )
        dp_rates = [x.item() for x in torch.linspace(0, 0.2, 9)]
        self.stage1 = make_stage(ResidualMishSEBlock, 64, 64, 3, stride=1, dp_rates=dp_rates[0:3])
        self.stage2 = make_stage(ResidualMishSEBlock, 64, 128, 3, stride=2, dp_rates=dp_rates[3:6])
        self.stage3 = make_stage(ResidualMishCBAMBlock, 128, 256, 3, stride=2, dp_rates=dp_rates[6:9])
        self.fpn_pool = nn.AdaptiveAvgPool2d((8, 8))
        self.fpn_fusion = nn.Sequential(
            nn.Conv2d(448, 384, 1, bias=False),
            nn.BatchNorm2d(384),
            nn.Mish(inplace=True),
            nn.Conv2d(384, 384, 3, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.Mish(inplace=True)
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.BatchNorm1d(384),
            nn.Dropout(0.4),
            nn.Linear(384, NUM_CLASSES)
        )
        _init_weights(self)
        self.stn.fc_loc[2].weight.data.zero_()
        self.stn.fc_loc[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, x):
        x = self.clahe(x)
        x = self.stn(x)
        x = self.stem(x)
        s1 = self.stage1(x)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        fpn = torch.cat([self.fpn_pool(s1), self.fpn_pool(s2), self.fpn_pool(s3)], dim=1)
        fused = self.fpn_fusion(fpn)
        features = self.gap(fused).flatten(1)
        return self.head(features)

# ======================================================================
# Família ResNet & WideResNet
# ======================================================================

class ResNetBasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1, act_layer=nn.ReLU):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.act1 = act_layer()
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.act2 = act_layer()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.act2(out)
        return out

class ResNet_Generator(nn.Module):
    def __init__(self, block, num_blocks, img_size=32, width_mul=1, act_layer=nn.ReLU):
        super().__init__()
        self.in_planes = 64 * width_mul
        self.act = act_layer()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64 * width_mul, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64 * width_mul),
            self.act
        )
        self.layer1 = self._make_layer(block, 64 * width_mul, num_blocks[0], stride=1, act_layer=act_layer)
        self.layer2 = self._make_layer(block, 128 * width_mul, num_blocks[1], stride=2, act_layer=act_layer)
        self.layer3 = self._make_layer(block, 256 * width_mul, num_blocks[2], stride=2, act_layer=act_layer)
        self.layer4 = self._make_layer(block, 512 * width_mul, num_blocks[3], stride=2, act_layer=act_layer)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512 * width_mul * block.expansion, NUM_CLASSES)
        )
        _init_weights(self)

    def _make_layer(self, block, planes, num_blocks, stride, act_layer):
        if num_blocks == 0: return nn.Sequential()
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s, act_layer))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.head(x)

# ======================================================================
# Nova Elite Suprema (Atingindo 99.7%+)
# ======================================================================

class WideResNet_18_CLAHE(nn.Module):
    def __init__(self, img_size=32, **kwargs):
        super().__init__()
        self.clahe = CLAHEModule(clip_limit=2.0, tile_grid_size=(8, 8))
        self.backbone = ResNet_Generator(ResNetBasicBlock, [2, 2, 2, 2], img_size=img_size, width_mul=4)
    
    def forward(self, x):
        x = self.clahe(x)
        return self.backbone(x)

class ResNet9_Pro_Max(nn.Module):
    def __init__(self, img_size=32, **kwargs):
        super().__init__()
        self.clahe = CLAHEModule(clip_limit=2.0, tile_grid_size=(8, 8))
        self.backbone = ResNet_Generator(ResidualMishSEBlock, [1, 1, 1, 1], img_size=img_size, act_layer=nn.Mish)
    
    def forward(self, x):
        x = self.clahe(x)
        return self.backbone(x)

class V8_Pyramid_Attention(nn.Module):
    def __init__(self, img_size: int = 32):
        super().__init__()
        self.clahe = CLAHEModule(clip_limit=2.0, tile_grid_size=(8, 8))
        self.stn = STNBlock(3)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Mish(inplace=True)
        )
        dp_rates = [x.item() for x in torch.linspace(0, 0.2, 9)]
        # Utilizando SEBlock (Attention) ao invés de apenas Mish em cada layer
        self.stage1 = make_stage(ResidualMishSEBlock, 64, 64, 3, stride=1, dp_rates=dp_rates[0:3])
        self.stage2 = make_stage(ResidualMishSEBlock, 64, 128, 3, stride=2, dp_rates=dp_rates[3:6])
        self.stage3 = make_stage(ResidualMishSEBlock, 128, 256, 3, stride=2, dp_rates=dp_rates[6:9])
        
        self.fpn_pool = nn.AdaptiveAvgPool2d((8, 8))
        self.fpn_fusion = nn.Sequential(
            nn.Conv2d(448, 384, 1, bias=False),
            nn.BatchNorm2d(384),
            nn.Mish(inplace=True),
            nn.Conv2d(384, 384, 3, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.Mish(inplace=True)
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.BatchNorm1d(384),
            nn.Dropout(0.4),
            nn.Linear(384, NUM_CLASSES)
        )
        _init_weights(self)
        self.stn.fc_loc[2].weight.data.zero_()
        self.stn.fc_loc[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, x):
        x = self.clahe(x)
        x = self.stn(x)
        x = self.stem(x)
        s1 = self.stage1(x)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        fpn = torch.cat([self.fpn_pool(s1), self.fpn_pool(s2), self.fpn_pool(s3)], dim=1)
        fused = self.fpn_fusion(fpn)
        features = self.gap(fused).flatten(1)
        return self.head(features)

class STN_WideResNet(nn.Module):
    def __init__(self, img_size=32, **kwargs):
        super().__init__()
        self.stn = STNBlock(3)
        self.backbone = ResNet_Generator(ResNetBasicBlock, [2, 2, 2, 2], img_size=img_size, width_mul=4)
        
        # Initialize STN as identity
        self.stn.fc_loc[2].weight.data.zero_()
        self.stn.fc_loc[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))
        
    def forward(self, x):
        x = self.stn(x)
        return self.backbone(x)

# ======================================================================
# Família VGG
# ======================================================================

cfg_vgg = {
    'VGG11': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M'],
    'VGG13': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M'],
    'VGG16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M'],
    'VGG19': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M'],
    'VGG_Shallow': [64, 'M', 128, 'M', 256, 256],
}

class VGG_Generator(nn.Module):
    def __init__(self, vgg_name, img_size=32, batch_norm=True, dropout=0.0):
        super().__init__()
        self.features = self._make_layers(cfg_vgg[vgg_name], batch_norm, dropout)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout if dropout > 0 else 0.5),
            nn.Linear(cfg_vgg[vgg_name][-2] if cfg_vgg[vgg_name][-1] == 'M' else cfg_vgg[vgg_name][-1], 512),
            nn.ReLU(True),
            nn.Dropout(dropout if dropout > 0 else 0.5),
            nn.Linear(512, NUM_CLASSES)
        )
        _init_weights(self)

    def forward(self, x):
        out = self.features(x)
        out = self.head(out)
        return out

    def _make_layers(self, cfg, batch_norm, dropout):
        layers = []
        in_channels = 3
        for x in cfg:
            if x == 'M':
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                conv2d = nn.Conv2d(in_channels, x, kernel_size=3, padding=1)
                if batch_norm:
                    seq = [conv2d, nn.BatchNorm2d(x), nn.ReLU(inplace=True)]
                else:
                    seq = [conv2d, nn.ReLU(inplace=True)]
                if dropout > 0:
                    seq.append(nn.Dropout2d(dropout))
                layers += seq
                in_channels = x
        return nn.Sequential(*layers)

MODEL_REGISTRY = {
    # "baseline": BaselineCNN_v1, # O fallback vai para v1
    # "baseline_v1": BaselineCNN_v1,
    # "baseline_v2": BaselineCNN_v2,
    # "baseline_bn": BaselineBN_v1,
    # "baseline_bn_v1": BaselineBN_v1,
    # "baseline_bn_v2": BaselineBN_v2,
    # "baseline_bn_dropout": BaselineBNDropout_v1,
    # "baseline_bn_dropout_v1": BaselineBNDropout_v1,
    # "baseline_bn_dropout_v2": BaselineBNDropout_v2,
    # "baseline_bn_dropout_v3": BaselineBNDropout_v3,
    # "baseline_bn_dropout_v4": BaselineBNDropout_v4,
    # "baseline_bn_dropout_v5": BaselineBNDropout_v5,
    # "baseline_bn_dropout_v6": BaselineBNDropout_v6,
    # "baseline_bn_dropout_v7": BaselineBNDropout_v7,
    # "baseline_bn_dropout_v8": BaselineBNDropout_v8,
    # "baseline_bn_dropout_v9": BaselineBNDropout_v9,
    # "resnet": SmallResNet,
    # "heavy_resnet": HeavyResNet,
    # "v7_pyramid": V7_Pyramid,
    # "v7_pyramid_clahe": V7_Pyramid_CLAHE,
    # "resnet9": lambda img_size=32, **kwargs: ResNet_Generator(ResNetBasicBlock, [1, 1, 1, 1], img_size=img_size),
    # "resnet9_64_64": lambda img_size=64, **kwargs: ResNet_Generator(ResNetBasicBlock, [1, 1, 1, 1], img_size=img_size),
    # "resnet9_128_128": lambda img_size=128, **kwargs: ResNet_Generator(ResNetBasicBlock, [1, 1, 1, 1], img_size=img_size),
    # #
    # "resnet14": lambda img_size=32, **kwargs: ResNet_Generator(ResNetBasicBlock, [2, 1, 1, 1], img_size=img_size),
    # "resnet18": lambda img_size=64, **kwargs: ResNet_Generator(ResNetBasicBlock, [2, 2, 2, 2], img_size=img_size),
    # "resnet34": lambda img_size=32, **kwargs: ResNet_Generator(ResNetBasicBlock, [3, 4, 6, 3], img_size=img_size),
    # "resnet18_mish": lambda img_size=32, **kwargs: ResNet_Generator(ResNetBasicBlock, [2, 2, 2, 2], img_size=img_size, act_layer=nn.Mish),
    # "resnet18_gelu": lambda img_size=32, **kwargs: ResNet_Generator(ResNetBasicBlock, [2, 2, 2, 2], img_size=img_size, act_layer=nn.GELU),
    # "wideresnet_18_2_1_64_64": lambda img_size=64, **kwargs: ResNet_Generator(ResNetBasicBlock,[1, 1, 1, 1], img_size=img_size, width_mul=2),
    # "wideresnet_18_2_1_48_48": lambda img_size=48, **kwargs: ResNet_Generator(ResNetBasicBlock,[1, 1, 1, 1], img_size=img_size, width_mul=2),
    # "wideresnet_18_4_1_64_64": lambda img_size=64, **kwargs: ResNet_Generator(ResNetBasicBlock, [1, 1, 1, 1],
    #                                                                           img_size=img_size, width_mul=2),
    # "wideresnet_18_4_1_48_48": lambda img_size=48, **kwargs: ResNet_Generator(ResNetBasicBlock, [1, 1, 1, 1],
    #                                                                           img_size=img_size, width_mul=2),

    # "wideresnet_18_2_1": lambda img_size=32, **kwargs: ResNet_Generator(ResNetBasicBlock,[1, 1, 1, 1], img_size=img_size, width_mul=2),
    # "wideresnet_18_4_1": lambda img_size=32, **kwargs: ResNet_Generator(ResNetBasicBlock, [1, 1, 1, 1], img_size=img_size, width_mul=4),
    # "wideresnet_18_6_1": lambda img_size=32, **kwargs: ResNet_Generator(ResNetBasicBlock, [1, 1, 1, 1], img_size=img_size, width_mul=6),
    # "wideresnet_18_8_1": lambda img_size=32, **kwargs: ResNet_Generator(ResNetBasicBlock, [1, 1, 1, 1], img_size=img_size, width_mul=8),
    # "wideresnet_18_8_64_64_1": lambda img_size=64, **kwargs: ResNet_Generator(ResNetBasicBlock, [1, 1, 1, 1], img_size=img_size, width_mul=8),
    # "wideresnet_18_4_64_64_1": lambda img_size=64, **kwargs: ResNet_Generator(ResNetBasicBlock, [1, 1, 1, 1], img_size=img_size, width_mul=4),
    "wideresnet_18_4_128_128_1": lambda img_size=64, **kwargs: ResNet_Generator(ResNetBasicBlock, [1, 1, 1, 1],
                                                                              img_size=img_size, width_mul=4),
    # "wideresnet_18_4_128_128_2": lambda img_size=128 ,**kwargs: ResNet_Generator(ResNetBasicBlock, [2,2, 2, 2],
    #                                                                           img_size=img_size, width_mul=4),

    # "wideresnet_18_2": lambda img_size=32, **kwargs: ResNet_Generator(ResNetBasicBlock, [2, 2, 2, 2], img_size=img_size, width_mul=2),
    # "wideresnet_18_4": lambda img_size=32, **kwargs: ResNet_Generator(ResNetBasicBlock, [2, 2, 2, 2], img_size=img_size, width_mul=4),
    # "wideresnet_18_6": lambda img_size=32, **kwargs: ResNet_Generator(ResNetBasicBlock, [2, 2, 2, 2], img_size=img_size, width_mul=6),
    # "wideresnet_18_8": lambda img_size=32, **kwargs: ResNet_Generator(ResNetBasicBlock, [2, 2, 2, 2], img_size=img_size, width_mul=8),
    # "wideresnet_18_8_64_64": lambda img_size=64, **kwargs: ResNet_Generator(ResNetBasicBlock, [2, 2, 2, 2], img_size=img_size, width_mul=8),
    # "wideresnet_18_4_64_64": lambda img_size=64, **kwargs: ResNet_Generator(ResNetBasicBlock, [2, 2, 2, 2], img_size=img_size, width_mul=4),
    # "resnet34_mish": lambda img_size=32, **kwargs: ResNet_Generator(ResNetBasicBlock, [3, 4, 6, 3], img_size=img_size, act_layer=nn.Mish),
    # "resnet9_gelu": lambda img_size=32, **kwargs: ResNet_Generator(ResNetBasicBlock, [1, 1, 1, 1], img_size=img_size, act_layer=nn.GELU),
    # "resnet9_gelu_64_64": lambda img_size=64, **kwargs: ResNet_Generator(ResNetBasicBlock, [1, 1, 1, 1], img_size=img_size, act_layer=nn.GELU),

    # "vgg11_bn": lambda img_size=32, **kwargs: VGG_Generator("VGG11", img_size=img_size, batch_norm=True),
    # "vgg13_bn": lambda img_size=32, **kwargs: VGG_Generator("VGG13", img_size=img_size, batch_norm=True),
    # "vgg16_bn": lambda img_size=32, **kwargs: VGG_Generator("VGG16", img_size=img_size, batch_norm=True),
    # "vgg19_bn": lambda img_size=32, **kwargs: VGG_Generator("VGG19", img_size=img_size, batch_norm=True),
    # "vgg11_nobn": lambda img_size=32, **kwargs: VGG_Generator("VGG11", img_size=img_size, batch_norm=False),
    # "vgg16_nobn": lambda img_size=32, **kwargs: VGG_Generator("VGG16", img_size=img_size, batch_norm=False),
    # "vgg11_bn_drop": lambda img_size=32, **kwargs: VGG_Generator("VGG11", img_size=img_size, batch_norm=True, dropout=0.2),
    # "vgg16_bn_drop": lambda img_size=32, **kwargs: VGG_Generator("VGG16", img_size=img_size, batch_norm=True, dropout=0.2),
    # "vgg_shallow_bn": lambda img_size=32, **kwargs: VGG_Generator("VGG_Shallow", img_size=img_size, batch_norm=True),
    # "vgg_shallow_drop": lambda img_size=32, **kwargs: VGG_Generator("VGG_Shallow", img_size=img_size, batch_norm=True, dropout=0.3),
    # "v7_pyramid": V7_Pyramid,
    # "wideresnet_18_clahe": WideResNet_18_CLAHE,
    # "resnet9_pro_max": ResNet9_Pro_Max,
    # "v8_pyramid_attention": V8_Pyramid_Attention,
    # "stn_wideresnet": STN_WideResNet,
}

def build_model(name: str, img_size: int = 32, **kwargs) -> nn.Module:
    """Instancia modelo pelo nome."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Modelo '{name}' não encontrado. Opções: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name](img_size=img_size, **kwargs)
