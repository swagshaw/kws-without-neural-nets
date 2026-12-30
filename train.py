"""Build the data and solve the model. No neural network, no gradient descent: autograd is switched off.

    python train.py prepare --train speech_commands_v0.02 --test speech_commands_test_set_v0.02
    python train.py fit                      # writes model.npz

PyTorch is used as a matrix library. The default size needs about 40 GB of GPU memory (or RAM, slowly);
--dims 200 needs far less and loses under one point.
"""
import argparse
import glob
import os
import time
import wave

import numpy as np
import torch

from kws import LABELS, RATE, Features

torch.set_grad_enabled(False)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SILENCE, UNKNOWN = LABELS.index("_silence_"), LABELS.index("_unknown_")


# ---- data ----------------------------------------------------------------------------------------------------

def read(path):
    with wave.open(path) as f:
        return np.frombuffer(f.readframes(f.getnframes()), "<i2")


def one_second(path):
    x = read(path)[:RATE]
    return np.pad(x, (0, RATE-len(x)))


def prepare(args):
    """Official split. Clips on the testing list are dropped, the official 12-class test set is used instead."""
    rng, root = np.random.default_rng(0), args.train
    listed = {s: set(open(f"{root}/{s}_list.txt").read().split()) for s in ("validation", "testing")}
    split = {"train": [], "dev": []}
    for word in sorted(d for d in os.listdir(root) if os.path.isdir(f"{root}/{d}") and d[0] != "_"):
        for name in sorted(os.listdir(f"{root}/{word}")):
            clip = f"{word}/{name}"
            if clip not in listed["testing"]:
                split["dev" if clip in listed["validation"] else "train"].append(
                    (clip, LABELS.index(word) if word in LABELS else UNKNOWN))
    noise = [read(p).astype("f4") for p in sorted(glob.glob(f"{root}/_background_noise_/*.wav"))]
    os.makedirs(args.data, exist_ok=True)
    for part, items in split.items():
        y = np.array([label for _, label in items])
        quiet = []
        for _ in range(int(np.bincount(y)[:10].mean())):       # background: first 80% for train, the rest for dev
            z = noise[rng.integers(len(noise))]
            cut = int(.8*len(z))
            start = rng.integers(0, cut-RATE) if part == "train" else rng.integers(cut, len(z)-RATE)
            quiet.append(np.clip(z[start:start+RATE]*rng.uniform(0, 1), -32768, 32767).astype("i2"))
        x = np.stack([one_second(f"{root}/{clip}") for clip, _ in items]+quiet)
        save(args.data, part, x, np.r_[y, np.full(len(quiet), SILENCE)])
    if args.test:
        items = [(p, i) for i, c in enumerate(LABELS) for p in sorted(glob.glob(f"{args.test}/{c}/*.wav"))]
        save(args.data, "test", np.stack([one_second(p) for p, _ in items]), np.array([i for _, i in items]))


def save(folder, part, x, y):
    np.savez(f"{folder}/{part}.npz", x=x, y=y)
    print(part, x.shape, np.bincount(y, minlength=12).tolist())


def augment(x, y, copies, seed=0, batch=4096):
    """The originals plus a fixed number of perturbed copies, made once: speed, shift, channel, background."""
    g, (n, size) = torch.Generator(device=DEV).manual_seed(seed), x.shape
    rand = lambda *shape: torch.rand(*shape, generator=g, device=DEV)
    background, parts = x[y == SILENCE].to(DEV).float(), [x]
    for _ in range(copies):
        out = torch.empty_like(x)
        for i in range(0, n, batch):
            b = x[i:i+batch].to(DEV).float()
            speed = torch.exp((2*rand(len(b), 1)-1)*.15)
            shift = (2*rand(len(b), 1)-1)*1600
            at = (torch.arange(size, device=DEV)[None]-size/2)*speed+size/2+shift
            k, f = at.floor().long(), at-at.floor()
            p0, p1, p2, p3 = (torch.gather(b, 1, (k+j).clamp(0, size-1)) for j in (-1, 0, 1, 2))
            v = p1+.5*f*(p2-p0+f*(2*p0-5*p1+4*p2-p3+f*(3*(p1-p2)+p3-p0)))                # cubic interpolation
            v = v*((k >= 1) & (k < size-2))
            tone = torch.nn.functional.interpolate((2*rand(len(b), 1, 6)-1)*4, size=size//2+1, mode="linear",
                                                   align_corners=True)[:, 0]            # +-4 dB, smooth
            v = torch.fft.irfft(torch.fft.rfft(v)*10**(tone/20), n=size)
            hiss = background[torch.randint(len(background), (len(b),), generator=g, device=DEV)]
            v = v+hiss*(rand(len(b), 1)*.3*(rand(len(b), 1) < .6))
            out[i:i+batch] = v.clamp(-32768, 32767).round().short().cpu()
        parts.append(out)
    return torch.cat(parts), y.repeat(copies+1)


# ---- closed-form solutions -----------------------------------------------------------------------------------

def projection(F, y, dims, rho=1.):
    """Whiten the within-class scatter, then keep the main axes: two eigendecompositions."""
    d, scatter = F.shape[1], 0
    for c in range(len(LABELS)):
        z = F[y == c].float()
        z = (z-z.mean(0)).double()
        scatter = scatter+z.T@z/len(z)/len(LABELS)
    e, u = torch.linalg.eigh(scatter)
    whiten = (u*(e+rho*e.mean())**-.5)@u.T
    _, u = torch.linalg.eigh(torch.cov((F[::3].float()@whiten.float()).T).double())
    return (whiten@u[:, d-dims:]).float()


def cholesky_solve(A, B, bs=4096):
    """Solve A X = B for a positive definite A, in place and in blocks. Only the lower triangle is read."""
    n, starts = len(A), range(0, len(A), bs)
    tri = torch.linalg.solve_triangular
    for s in starts:
        e = min(n, s+bs)
        A[s:e, s:e] = torch.linalg.cholesky(A[s:e, s:e])
        if e < n:
            A[e:, s:e] = tri(A[s:e, s:e], A[e:, s:e].T, upper=False).T
            for q in range(e, n, bs):
                A[q:, q:q+bs] -= A[q:, s:e]@A[q:q+bs, s:e].T
    for s in starts:
        B[s:s+bs] = tri(A[s:s+bs, s:s+bs], B[s:s+bs]-A[s:s+bs, :s]@B[:s], upper=False)
    for s in reversed(starts):
        e = min(n, s+bs)
        B[s:e] = tri(A[s:e, s:e].T, B[s:e]-A[e:, s:e].T@B[e:], upper=True)
    return B


def polynomial_ridge(Z, y, lam, batch=8192, blocks=6):
    """Least squares to +-1 targets on all products of two projected features; every class weighs the same."""
    n, d = Z.shape
    i, j = torch.triu_indices(d, d, device=DEV)
    mean, scale, size = Z.mean(0), Z.std(), len(i)+d+1
    weight = 1/torch.bincount(y).float()[y]
    weight = (weight/weight.mean())[:, None].sqrt()
    target = torch.nn.functional.one_hot(y, len(LABELS)).float()*2-1
    A, B = torch.zeros(size, size, device=DEV), torch.zeros(size, len(LABELS), device=DEV)
    cuts = torch.linspace(0, size, blocks+1).long().tolist()
    for q in range(0, n, batch):
        z, w = (Z[q:q+batch]-mean)/scale, weight[q:q+batch]
        p = torch.cat([torch.ones_like(w), z, z[:, i]*z[:, j]/d**.5], 1)*w
        B += p.T@(target[q:q+batch]*w)
        for a, b in zip(cuts, cuts[1:]):                                                # lower blocks only
            A[a:, a:b].addmm_(p[:, a:].T, p[:, a:b])
    A /= n
    A.diagonal().add_(lam)
    return cholesky_solve(A, B/n), mean, scale


def fit(args):
    start = time.time()
    d = np.load(f"{args.data}/train.npz")
    x, y = torch.from_numpy(d["x"]), torch.from_numpy(d["y"]).long()
    features = Features(torch, lambda a: torch.as_tensor(a, device=DEV,
                                                         dtype=torch.float32 if a.dtype.kind == "f" else torch.long))
    quiet = torch.cat([features.swing(b.to(DEV).float()) for b in x[y == SILENCE].split(1024)]).median()
    F = torch.cat([features(b.to(DEV).float()).half() for b in x.split(512)])
    P = projection(F, y.to(DEV), args.dims)
    del F
    x, y = augment(x, y, args.copies)
    print(f"{len(y)} clips ({args.copies+1}x), {P.shape[0]} features -> {args.dims}  {time.time()-start:.0f}s")
    Z = torch.cat([features(b.to(DEV).float())@P for b in x.split(512)])
    weights, mean, scale = polynomial_ridge(Z, y.to(DEV), args.ridge)
    half = lambda t: t.cpu().numpy().astype("f2")
    np.savez_compressed(args.output, project=half(P), weights=half(weights), mean=mean.cpu().numpy(),
                        scale=scale.cpu().numpy(), swing=quiet.cpu().numpy())
    print(f"{args.output}: {os.path.getsize(args.output)/1e6:.1f} MB  {time.time()-start:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("prepare", "fit"))
    parser.add_argument("--data", default="data", help="folder of train.npz, dev.npz and test.npz")
    parser.add_argument("--train", help="extracted speech_commands_v0.02")
    parser.add_argument("--test", help="extracted speech_commands_test_set_v0.02")
    parser.add_argument("--dims", type=int, default=340)
    parser.add_argument("--copies", type=int, default=4, help="perturbed copies of the training set")
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--output", default="model.npz")
    options = parser.parse_args()
    {"prepare": prepare, "fit": fit}[options.step](options)
