"""Train the dual-head transcode detector (timm convnext_atto, 1-channel 512x32 patches) on MPS.

python train.py --data data --out runs/main --steps 12000 [--resume] [--cooldown-seconds 60]
"""
import argparse, json, os, time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import features as F

CLASSES = ["lossless", "mp3_128", "mp3_320", "aac_128", "aac_256", "opus_96", "opus_160", "upsampled"]


class Detector(nn.Module):
    """Input: float32 [B, 1, 512, 32], uint8 patch / 255. Outputs binary logits [B, 2] (0 = lossless), codec logits [B, 8]."""

    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = timm.create_model("convnext_atto", pretrained=pretrained, in_chans=1, num_classes=0)
        d = self.backbone.num_features
        self.binary = nn.Linear(d, 2)
        self.codec = nn.Linear(d, len(CLASSES))

    def forward(self, x):
        h = self.backbone((x - 0.5) / 0.25)
        return self.binary(h), self.codec(h)


class Patches:
    """uint8 [N, 512, 32] .npy read with pread, so touched pages don't pile up in this process's RSS."""

    def __init__(self, path):
        self.f = open(path, "rb")
        major, _ = np.lib.format.read_magic(self.f)
        shape, _, _ = (np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0)(self.f)
        self.off, self.n, self.size = self.f.tell(), shape[0], F.ROWS * F.FRAMES

    def __len__(self):
        return self.n

    def get(self, idx):
        fd = self.f.fileno()
        return np.stack([np.frombuffer(os.pread(fd, self.size, self.off + int(i) * self.size), np.uint8) for i in idx]).reshape(-1, 1, F.ROWS, F.FRAMES)


def augment(x, rng):
    """x uint8 [B,1,512,32]. Gain change = dB offset on non-floor pixels; a few masked frames. No frequency masks:
    blanking a high band would draw a fake cutoff."""
    x = x.astype(np.int16)
    shift = rng.integers(-14, 15, size=(len(x), 1, 1, 1))  # about +-6 dB
    x = np.where(x > 0, np.clip(x + shift, 1, 255), 0)
    for b in range(len(x)):
        if rng.random() < 0.5:
            s = rng.integers(0, F.FRAMES - 4)
            x[b, :, :, s:s + rng.integers(1, 5)] = 0
    return x.astype(np.uint8)


def to_tensor(x, device):
    return torch.from_numpy(x).to(device).float().div_(255)


def losses(bl, cl, y, bw):
    yb = (y != 0).long()
    return Fn.cross_entropy(bl.float(), yb, weight=bw), Fn.cross_entropy(cl.float(), y)


@torch.no_grad()
def evaluate(model, data, y, device, batch=128):
    model.eval()
    pb, pc = [], []
    for i in range(0, len(data), batch):
        idx = np.arange(i, min(i + batch, len(data)))
        bl, cl = model(to_tensor(data.get(idx), device))
        pb.append(bl.float().softmax(1)[:, 1].cpu())
        pc.append(cl.float().argmax(1).cpu())
    model.train()
    pb, pc = torch.cat(pb).numpy(), torch.cat(pc).numpy()
    lossless = y == 0
    fp = float((pb[lossless] > 0.5).mean())
    tp = float((pb[~lossless] > 0.5).mean())
    return {"codec_acc": float((pc == y).mean()), "binary_bal_acc": (1 - fp + tp) / 2, "lossless_fp": fp, "transcode_recall": tp}


def save(path, obj):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/main")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--cooldown-seconds", type=float, default=0, help="sleep this long every 1000 steps (fanless Mac)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)

    data = Path(a.data)
    train = Patches(data / "train_x.npy")
    ytrain = np.array(json.load(open(data / "train_meta.json"))["y"])
    val = Patches(data / "val_x.npy")
    yval = np.array(json.load(open(data / "val_meta.json"))["y"])
    assert len(ytrain) == len(train) and len(yval) == len(val)

    model = Detector(pretrained=not a.resume).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 5_000_000, n_params
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + np.cos(np.pi * min(1, s / a.steps))))
    amp = not a.no_amp and dev.type in ("mps", "cuda")
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    # 1 lossless : 7 transcoded patches, so weight lossless 7x in the binary head
    bw = torch.tensor([7.0, 1.0], device=dev)

    step, best = 0, -1.0
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        step, best = ck["step"], ck["best"]
        torch.set_rng_state(ck["torch_rng"])
        print(f"resumed at step {step}", flush=True)
    log = open(out / "log.jsonl", "a")
    print(f"params {n_params:,}  train {len(train):,}  val {len(val):,}  amp {amp}", flush=True)

    per_epoch = len(train) // a.batch
    t0, model = time.time(), model.train()
    while step < a.steps:
        # the batch order is a pure function of (seed, step), so --resume continues the same sequence
        epoch, pos = divmod(step, per_epoch)
        perm = np.random.default_rng(a.seed + epoch).permutation(len(train))
        idx = np.sort(perm[pos * a.batch:(pos + 1) * a.batch])
        rng = np.random.default_rng((a.seed, step))
        x = to_tensor(augment(train.get(idx), rng), dev)
        y = torch.from_numpy(ytrain[idx]).to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            bl, cl = model(x)
        lb, lc = losses(bl, cl, y, bw)
        opt.zero_grad(set_to_none=True)
        scaler.scale(lb + lc).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1

        if step % 50 == 0:
            rec = {"step": step, "loss_bin": round(lb.item(), 4), "loss_codec": round(lc.item(), 4),
                   "lr": sched.get_last_lr()[0], "it_s": round(50 / (time.time() - t0), 1)}
            if dev.type == "mps":
                rec["mps_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            t0 = time.time()
        if step % a.eval_every == 0 or step == a.steps:
            m = evaluate(model, val, yval, dev)
            m["step"] = step
            print("val", json.dumps(m), flush=True)
            log.write(json.dumps({"val": m}) + "\n")
            if m["binary_bal_acc"] + m["codec_acc"] > best:
                best = m["binary_bal_acc"] + m["codec_acc"]
                save(out / "best.pt", {"model": model.state_dict(), "step": step, "val": m, "classes": CLASSES})
        if step % a.ckpt_every == 0 or step == a.steps:
            save(out / "last.pt", {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                                   "scaler": scaler.state_dict(), "step": step, "best": best, "torch_rng": torch.get_rng_state()})
            log.flush()
        if a.cooldown_seconds and step % 1000 == 0 and step < a.steps:
            print(f"cooldown {a.cooldown_seconds}s", flush=True)
            time.sleep(a.cooldown_seconds)
            t0 = time.time()


if __name__ == "__main__":
    main()
