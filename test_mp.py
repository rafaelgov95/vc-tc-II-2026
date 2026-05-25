import multiprocessing
import concurrent.futures
from torchvision import datasets, transforms
import torch
from torch.utils.data import DataLoader

def worker(loader):
    print("Worker got loader with len", len(loader))
    return True

if __name__ == '__main__':
    # use fork
    multiprocessing.set_start_method('fork', force=True)
    d = datasets.FakeData(100, (3, 32, 32), 10, transforms.ToTensor())
    loader = DataLoader(d, batch_size=10)
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        f = ex.submit(worker, loader)
        print(f.result())
