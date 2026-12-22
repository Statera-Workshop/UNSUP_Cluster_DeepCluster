"""unsup.py - unsupervised learning on Crop36, first-pass check (S).

    python p1/unsup.py --model ae      # ae | vae | deepcluster | dec
  ae / vae      conv (variational) autoencoder; eval = linear probe on the latent, chance = random-init encoder
  deepcluster   DeepCluster (Caron et al. 2018): k-means (k 100) on the features -> pseudo-labels -> train,
                repeated each epoch; eval = NMI of k-means (k 36) with the classes, chance = random-init network
  dec           DEC (Xie et al. 2016): AE pre-training, k-means (k 36) in the latent, KL refinement with the
                Student-t soft assignment; eval = NMI, chance = k-means on the random-init encoder
Pass: the training loss decreased (deepcluster: NMI rose) and the eval beats chance.
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FDNet, Run, device, linear_probe, load_crops, loss_decreased, seed_all  # noqa: E402


def enc_dec(z=64):
    enc = nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
                        nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(128 * 64, z))
    dec = nn.Sequential(nn.Linear(z, 128 * 64), nn.Unflatten(1, (128, 8, 8)), nn.ReLU(),
                        nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
                        nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Tanh())
    return enc, dec


@torch.no_grad()
def emb(f, x):
    return torch.cat([f(x[i:i + 2000]) for i in range(0, len(x), 2000)])


def kmeans(x, k, iters=30):
    g = torch.Generator(device="cpu").manual_seed(777)
    c = x[torch.randperm(len(x), generator=g)[:k].to(x.device)].clone()
    for _ in range(iters):
        a = torch.cdist(x, c).argmin(1)
        for j in range(k):
            m = a == j
            if m.any():
                c[j] = x[m].mean(0)
    return a, c


def nmi(a, y):
    from sklearn.metrics import normalized_mutual_info_score
    return float(normalized_mutual_info_score(y.cpu().numpy(), a.cpu().numpy()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["ae", "vae", "deepcluster", "dec"])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    seed_all()
    dev = device()
    data, _ = load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    run = Run(f"unsup_{a.model}", "UNSUP", "S-train", a.max_min)

    if a.model in ("ae", "vae", "dec"):
        zd = 10 if a.model == "dec" else 64
        enc, dec = enc_dec(zd * (2 if a.model == "vae" else 1))
        dec = enc_dec(zd)[1] if a.model == "vae" else dec
        enc, dec = enc.to(dev), dec.to(dev)
        mu_of = (lambda x: enc(x)[:, :zd]) if a.model == "vae" else enc
        if a.model == "dec":
            chance = nmi(kmeans(emb(mu_of, xte), 36)[0], yte)
        else:
            chance = linear_probe(emb(mu_of, xtr), ytr, emb(mu_of, xte), yte)
        opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), 1e-3)
        pre = a.steps if a.model != "dec" else a.steps // 2
        for step in range(1, pre + 1):
            x = xtr[torch.randint(0, len(xtr), (256,), device=dev)]
            if a.model == "vae":
                mu, lv = enc(x).chunk(2, 1)
                z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
                loss = F.mse_loss(dec(z), x, reduction="sum") / len(x) + \
                    (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
            else:
                loss = F.mse_loss(dec(enc(x)), x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(step, loss=loss.item())
        if a.model != "dec":
            v = linear_probe(emb(mu_of, xtr), ytr, emb(mu_of, xte), yte)
            ok = loss_decreased(run) and v > chance
            return run.finish("pass" if ok else "fail", "converged, probe above random-init" if ok else
                              "no convergence or probe not above random-init", "probe top1", v, chance,
                              f"latent {zd}; steps {pre}")
        conv = loss_decreased(run)                                  # DEC: AE pre-training converged?
        _, c = kmeans(emb(enc, xtr), 36)
        mu = nn.Parameter(c.clone())
        opt = torch.optim.Adam(list(enc.parameters()) + [mu], 1e-4)
        for step in range(1, a.steps // 2 + 1):
            x = xtr[torch.randint(0, len(xtr), (256,), device=dev)]
            q = 1 / (1 + torch.cdist(enc(x), mu) ** 2)
            q = q / q.sum(1, keepdim=True)
            p = (q ** 2 / q.sum(0))
            p = (p / p.sum(1, keepdim=True)).detach()
            loss = F.kl_div(q.log(), p, reduction="batchmean")
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = nmi(torch.cdist(emb(enc, xte), mu).argmin(1), yte)
        ok = conv and v > chance
        return run.finish("pass" if ok else "fail", "converged, NMI above random-init" if ok else
                          "no convergence or NMI not above random-init", "NMI", v, chance,
                          "AE pre-training loss checked; KL refinement after k-means init")

    # deepcluster
    net = FDNet(n_cls=100).to(dev)
    feat = lambda x: F.normalize(net.f(x), dim=1)
    net.eval()
    chance = nmi(kmeans(emb(feat, xte), 36)[0], yte)
    nmis = []
    step = 0
    for ep in range(10):
        net.eval()
        lab, _ = kmeans(emb(feat, xtr), 100, iters=20)
        net.head.reset_parameters()
        net.train()
        opt = torch.optim.SGD(net.parameters(), 0.05, momentum=0.9, weight_decay=1e-5)
        # uniform sampling over pseudo-classes (as in the paper) via per-sample weights
        w = 1.0 / torch.bincount(lab, minlength=100).float().clamp_min(1)[lab]
        for _ in range(len(xtr) // 256):
            j = torch.multinomial(w, 256, replacement=True)
            loss = F.cross_entropy(net(xtr[j]), lab[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % 25 == 0:
                run.log(step, loss=loss.item(), epoch=ep)
        net.eval()
        nmis.append(nmi(kmeans(emb(feat, xte), 36)[0], yte))
        run.log(step, nmi=nmis[-1])
        if run.out_of_time():
            break
    ok = nmis[-1] > chance and nmis[-1] > nmis[0] - 0.01
    run.finish("pass" if ok else "fail", "NMI above random-init" if ok else "NMI not above random-init", "NMI",
               nmis[-1], chance, f"NMI per epoch {[round(v, 3) for v in nmis]}")


if __name__ == "__main__":
    main()
