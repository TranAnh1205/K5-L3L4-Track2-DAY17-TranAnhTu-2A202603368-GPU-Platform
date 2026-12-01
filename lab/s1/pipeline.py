from __future__ import annotations
import numpy as np, torch, torch.nn.functional as F, torchvision
from lab.common import DATA

IMAGE_SIZE = 64
BATCH_SIZE = 128
INFER_BATCH = 256
NUM_WORKERS = 2
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)
_STATS = {}

def _prep_gpu(x: torch.Tensor, half: bool = False) -> torch.Tensor:
    key = x.device
    if key not in _STATS:
        m = torch.tensor(MEAN, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
        s = torch.tensor(STD, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
        _STATS[key] = (m, s)
    m, s = _STATS[key]
    x = x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False, antialias=True)
    x = (x - m) / s
    if half:
        return x.to(dtype=torch.float16, memory_format=torch.channels_last)
    return x.to(memory_format=torch.channels_last)

class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x, self.y = d[f"x_{split}"], d[f"y_{split}"]
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return torch.from_numpy(self.x[i]), int(self.y[i])

def build_model(): return torchvision.models.resnet18(num_classes=10)
def make_optimizer(model): return torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
def train_loader():
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
    pin_memory=True, persistent_workers=True)
def infer_loader():
    return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH, shuffle=False, num_workers=NUM_WORKERS,
    pin_memory=True, persistent_workers=True)

def train_one_epoch(model, opt, loader, device):
    torch.backends.cudnn.benchmark = True
    model.to(memory_format=torch.channels_last).train()
    scaler = torch.amp.GradScaler("cuda")
    loss_tensors = []
    for x, y in loader:
        x = _prep_gpu(x.to(device, non_blocking=True))
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        loss_tensors.append(loss.detach())
    return [float(v) for v in torch.stack(loss_tensors).cpu().tolist()]

def prepare_for_inference(model, device):
    torch.backends.cudnn.benchmark = True
    return model.to(device=device, memory_format=torch.channels_last).half().eval()

@torch.no_grad()
def infer_step(model, x):
    return model(_prep_gpu(x, half=True))
