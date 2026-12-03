"""Does re-estimating BatchNorm statistics on the held-out movie help its tube maps? (label-free adaptation, pixel
metrics on the held-out movie's trace crops; labels used only to score). python -m prototypes.four_movies.adabn"""
import copy
import numpy as np
import torch
from sparsetrack.learned import load_model

FOLD = {"ld": "runs/tube_net/tn4_m2m1wt.pt", "m2": "runs/tube_net/tn4_ldm1wt.pt", "m1": "runs/tube_net/tn4_ldm2wt.pt",
        "wt": "prototypes/learned_flood/models/tubes_bn_real_ld_m2_m1.pt"}


def ap(score, y):
    o = np.argsort(-score)
    y = y[o]
    tp = np.cumsum(y)
    prec = tp / (np.arange(len(y)) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


@torch.no_grad()
def predict(net, x, bs=64):
    return np.concatenate([torch.sigmoid(net(torch.from_numpy(x[i:i + bs].astype(np.float32)))[:, 0]).numpy() for i in range(0, len(x), bs)])


@torch.no_grad()
def adapt(net, x, blend=1.0, bs=64):
    """BatchNorm running statistics re-estimated on ``x`` (cumulative average), mixed with the stored ones."""
    net = copy.deepcopy(net)
    bns = [m for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    old = [(m.running_mean.clone(), m.running_var.clone()) for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    net.train()
    for i in range(0, len(x), bs):
        net(torch.from_numpy(x[i:i + bs].astype(np.float32)))
    net.eval()
    for m, (mu, var) in zip(bns, old):
        m.running_mean.copy_(blend * m.running_mean + (1 - blend) * mu)
        m.running_var.copy_(blend * m.running_var + (1 - blend) * var)
    return net


def metrics(p, body, w):
    s = w > 0
    y = body[s] > 0
    q = p[s]
    rec = float((q[y] >= 0.5).mean())
    fal = float((q[~y] >= 0.5).mean())
    sub = np.random.default_rng(0).choice(len(q), min(len(q), 400000), replace=False)
    return f"recall {100 * rec:5.1f}% false {100 * fal:5.2f}% AP {ap(q[sub], y[sub].astype(float)):.3f}"


for m, path in FOLD.items():
    d = np.load(f"runs/tube_net/shards/real3_{m}.npz")
    x, body, w = d["x"], d["body"], d["w"]
    net = load_model(path, "cpu")
    print(f"{m} ({len(x)} crops, held-out net {path.split('/')[-1]})")
    print("   stored statistics      :", metrics(predict(net, x), body, w))
    for blend in (0.5, 1.0):
        print(f"   re-estimated, blend {blend}:", metrics(predict(adapt(net, x, blend), x), body, w))
