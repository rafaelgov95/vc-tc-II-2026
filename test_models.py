import torch
from models import MODEL_REGISTRY, build_model

def test_all():
    print(f"Testando {len(MODEL_REGISTRY)} modelos registrados...")
    success = 0
    failed = []
    
    for name in MODEL_REGISTRY:
        try:
            # Força size 64 para v7, resnet, vgg
            img_size = 64 if any(k in name for k in ['v7', 'resnet', 'vgg']) else 32
            model = build_model(name, img_size=img_size)
            x = torch.randn(2, 3, img_size, img_size)
            _ = model(x)
            print(f"[OK] {name:30s} (Img: {img_size}x{img_size})")
            success += 1
        except Exception as e:
            print(f"[ERRO] {name}: {e}")
            failed.append(name)
            
    print(f"\nResumo: {success} OK, {len(failed)} Falhas.")
    if failed:
        print("Modelos com erro:", failed)

if __name__ == "__main__":
    test_all()
