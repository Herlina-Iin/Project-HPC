"""Mesin inferensi untuk aplikasi demo skrining TB.
Dipisah dari app.py agar worker DataLoader berfungsi (termasuk di Windows).
Alat bantu prioritisasi untuk pembelajaran; bukan alat diagnosis."""
import time, math, copy
from pathlib import Path
import numpy as np, psutil, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
IMG_EXT = (".png", ".jpg", ".jpeg")


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(blk(3, 16), blk(16, 32), blk(32, 64), blk(64, 128))
        self.head = nn.Linear(128, 1)
    def forward(self, x):
        return self.head(F.adaptive_avg_pool2d(self.features(x), 1).flatten(1))


def build_model(name):
    if name == "smallcnn": return SmallCNN()
    if name == "densenet121":
        m = models.densenet121(weights=None); m.classifier = nn.Linear(m.classifier.in_features, 1); return m
    if name == "resnet50":
        m = models.resnet50(weights=None); m.fc = nn.Linear(m.fc.in_features, 1); return m
    raise ValueError(name)


def load_model(hasil_dir, name):
    m = build_model(name)
    m.load_state_dict(torch.load(Path(hasil_dir) / f"{name}_best.pt", map_location="cpu"))
    return m.eval()


def eval_tf(img):
    return transforms.Compose([transforms.Resize((img, img)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def list_images(folder):
    return sorted(str(p) for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT and p.stat().st_size > 0)


def build_cache(paths, img, progress=None):
    arr = np.zeros((len(paths), img, img), dtype=np.uint8)
    for i, p in enumerate(paths):
        arr[i] = np.asarray(Image.open(p).convert("L").resize((img, img), Image.BILINEAR))
        if progress and (i % 50 == 0 or i == len(paths) - 1): progress((i + 1) / len(paths))
    return torch.from_numpy(arr)


class QueueDS(Dataset):
    def __init__(self, paths, img, cache, order):
        self.paths, self.img, self.cache, self.order, self.tf = paths, img, cache, order, None
        self.m = torch.tensor(MEAN).view(3, 1, 1); self.s = torch.tensor(STD).view(3, 1, 1)
    def __len__(self): return len(self.order)
    def __getitem__(self, i):
        k = self.order[i]
        if self.cache is not None:
            x = self.cache[k].float().div_(255).unsqueeze(0).expand(3, -1, -1)
            return ((x - self.m) / self.s).contiguous()
        if self.tf is None: self.tf = eval_tf(self.img)
        return self.tf(Image.open(self.paths[k]).convert("RGB"))


def make_order(n_unique, n):
    base = list(range(n_unique))
    return (base * math.ceil(n / n_unique))[:n]


def _sync(device):
    if device.type == "cuda": torch.cuda.synchronize()


def run_queue_iter(model, paths, order, cache, device, img, threads, bs, workers, pin, amp, cl, warmup=2):
    """Generator: setelah tiap batch menghasilkan (selesai, indeks_unik_batch, skor_batch, detik_berjalan)."""
    torch.set_num_threads(threads)
    model = copy.deepcopy(model).to(device).eval()
    if cl: model = model.to(memory_format=torch.channels_last)
    dt = torch.float16 if device.type == "cuda" else torch.bfloat16
    def fwd(x):
        if cl: x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=dt, enabled=amp):
            return model(x)
    with torch.inference_mode():
        for _ in range(warmup): fwd(torch.randn(min(bs, 8), 3, img, img).to(device))
        _sync(device)
    dl = DataLoader(QueueDS(paths, img, cache, order), batch_size=bs, shuffle=False, num_workers=workers,
                    pin_memory=pin and device.type == "cuda")
    done = 0
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        t0 = time.perf_counter()
        for x in dl:
            x = x.to(device, non_blocking=pin)
            p = torch.sigmoid(fwd(x)).squeeze(1).float().cpu().numpy(); _sync(device)
            idx = order[done:done + len(p)]; done += len(p)
            yield done, idx, p, time.perf_counter() - t0


def ram_mb():
    p = psutil.Process()
    try: return (p.memory_info().rss + sum(c.memory_info().rss for c in p.children(recursive=True))) / 2**20
    except Exception: return float("nan")


def vram_mb(device):
    return torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None


def target_layer(model, name):
    return {"densenet121": lambda: model.features, "resnet50": lambda: model.layer4, "smallcnn": lambda: model.features}[name]()


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._fwd)
    def _fwd(self, m, i, o):
        self.acts = o; o.register_hook(lambda g: setattr(self, "grads", g)); return o.clone()
    def __call__(self, x):
        self.model.zero_grad(set_to_none=True); out = self.model(x); out[0, 0].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True); cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return torch.sigmoid(out).item(), cam.detach().cpu().numpy()


def predict_single(model, name, pil_img, img, device, threads, with_cam=False):
    torch.set_num_threads(threads); m = copy.deepcopy(model).to(device).eval()
    tf = eval_tf(img); t0 = time.perf_counter()
    x = tf(pil_img.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode(): prob = torch.sigmoid(m(x)).item()
    _sync(device); res = dict(skor=prob, waktu_s=time.perf_counter() - t0)
    if with_cam:
        m2 = copy.deepcopy(model).to(device).eval(); gc = GradCAM(m2, target_layer(m2, name))
        t1 = time.perf_counter(); _, cam = gc(x.clone()); res["waktu_gradcam_s"] = time.perf_counter() - t1; res["cam"] = cam
    return res
