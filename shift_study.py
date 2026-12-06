"""When the slides come from a new lab: accuracy, calibration and abstention under stain shift (PathMNIST).

PathMNIST (MedMNIST v2, CC BY 4.0) = 28x28 H&E colorectal tissue tiles, 9 classes.
  train/val: NCT-CRC-HE-100K (one center)    test: CRC-VAL-HE-7K (a different center)
So "val" measures in-distribution performance and "test" measures performance after a real site shift.
Run: python shift_study.py data/pathmnist.npz   (CPU, about 10-20 minutes; writes outputs/)
"""
import json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix

torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(max(1, os.cpu_count() - 1))
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "outputs"); os.makedirs(OUT, exist_ok=True)
CLASSES = ["adipose", "background", "debris", "lymphocytes", "mucus", "smooth muscle", "normal mucosa", "stroma", "tumor epithelium"]
d = np.load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data", "pathmnist.npz"), allow_pickle=False)
def prep(x): return torch.tensor(x, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
Xtr, Xva, Xte = prep(d["train_images"]), prep(d["val_images"]), prep(d["test_images"])
ytr, yva, yte = [torch.tensor(d[k].ravel(), dtype=torch.long) for k in ("train_labels", "val_labels", "test_labels")]
print("sizes", len(Xtr), len(Xva), len(Xte))

class Net(nn.Module):
    def __init__(s):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        s.f = nn.Sequential(c(3, 32), c(32, 32), nn.MaxPool2d(2), c(32, 64), c(64, 64), nn.MaxPool2d(2), c(64, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        s.drop = nn.Dropout(0.3); s.head = nn.Linear(128, 9)
    def forward(s, x): return s.head(s.drop(s.f(x)))

def stain_jitter(x):
    """Cheap stand-in for stain augmentation: random per-channel gain/bias, brightness, contrast and saturation."""
    b = x.shape[0]
    gain = 1 + 0.15 * torch.randn(b, 3, 1, 1); bias = 0.05 * torch.randn(b, 3, 1, 1)
    x = x * gain + bias
    g = x.mean(1, keepdim=True); sat = 1 + 0.3 * torch.randn(b, 1, 1, 1)
    x = g + (x - g) * sat
    m = x.mean((1, 2, 3), keepdim=True); con = 1 + 0.2 * torch.randn(b, 1, 1, 1)
    return ((x - m) * con + m).clamp(0, 1)

def train(aug, epochs=6):
    torch.manual_seed(1); net = Net(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * (len(Xtr) // 256 + 1))
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xtr)); t = time.time()
        for i in range(0, len(Xtr), 256):
            idx = perm[i:i + 256]; x = Xtr[idx]
            if aug: x = stain_jitter(x)
            if torch.rand(1) < 0.5: x = x.flip(3)
            if torch.rand(1) < 0.5: x = x.flip(2)
            loss = F.cross_entropy(net(x), ytr[idx]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        print(f"aug={aug} epoch {ep + 1} loss {loss.item():.3f} {time.time() - t:.0f}s", flush=True)
    return net.eval()

@torch.no_grad()
def logits(net, X): return torch.cat([net(X[i:i + 1024]) for i in range(0, len(X), 1024)])
@torch.no_grad()
def features(net, X): return torch.cat([net.f(X[i:i + 1024]) for i in range(0, len(X), 1024)]).numpy()

def ece(p, y, bins=15):
    conf, pred = p.max(1); e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any(): e += m.float().mean().item() * abs((pred[m] == y[m]).float().mean().item() - conf[m].mean().item())
    return e

def fit_temperature(lg, y):
    t = torch.zeros(1, requires_grad=True); opt = torch.optim.LBFGS([t], lr=0.1, max_iter=100)
    def step():
        opt.zero_grad(); l = F.cross_entropy(lg / t.exp(), y); l.backward(); return l
    opt.step(step); return float(t.detach().exp())

def risk_coverage(p, y):
    conf, pred = p.max(1); o = torch.argsort(conf, descending=True); correct = (pred[o] == y[o]).float()
    cov = torch.arange(1, len(y) + 1) / len(y); acc = correct.cumsum(0) / torch.arange(1, len(y) + 1)
    return cov.numpy(), acc.numpy()

res = {"data": {"train": len(Xtr), "val_same_center": len(Xva), "test_new_center": len(Xte)}}
nets = {"baseline": train(False), "stain_jitter": train(True)}
curves = {}
for name, net in nets.items():
    lv, lt = logits(net, Xva), logits(net, Xte)
    T = fit_temperature(lv, yva)                    # calibrated on the SAME-center validation set only
    pv, pt, ptT = lv.softmax(1), lt.softmax(1), (lt / T).softmax(1)
    acc = lambda p, y: float((p.argmax(1) == y).float().mean())
    cov, a = risk_coverage(ptT, yte); curves[name] = (cov, a)
    at = lambda c: float(a[int(c * len(a)) - 1])
    cm = confusion_matrix(yte.numpy(), pt.argmax(1).numpy(), labels=range(9))
    res[name] = {"val_acc": round(acc(pv, yva), 4), "test_acc": round(acc(pt, yte), 4),
                 "val_ece": round(ece(pv, yva), 4), "test_ece": round(ece(pt, yte), 4),
                 "temperature": round(T, 3), "test_ece_after_temp": round(ece(ptT, yte), 4),
                 "test_mean_confidence": round(float(ptT.max(1).values.mean()), 4),
                 "test_acc_at_coverage": {f"{c:.0%}": round(at(c), 4) for c in (1.0, 0.9, 0.8, 0.7, 0.5)},
                 "test_recall_by_class": {CLASSES[i]: round(float(cm[i, i] / max(cm[i].sum(), 1)), 3) for i in range(9)},
                 "test_top_confusions": sorted([(CLASSES[i], CLASSES[j], int(cm[i, j])) for i in range(9) for j in range(9) if i != j], key=lambda r: -r[2])[:5]}
    if name == "baseline": cm_base = cm

# Can we even tell the two centers apart? Domain classifier on frozen features (higher AUC = bigger shift).
fv, ft = features(nets["baseline"], Xva), features(nets["baseline"], Xte)
Xd = np.vstack([fv, ft]); yd = np.r_[np.zeros(len(fv)), np.ones(len(ft))]; idx = np.random.permutation(len(yd)); h = len(idx) // 2
clf = LogisticRegression(max_iter=2000).fit(Xd[idx[:h]], yd[idx[:h]])
res["domain_classifier_auc"] = round(float(roc_auc_score(yd[idx[h:]], clf.predict_proba(Xd[idx[h:]])[:, 1])), 4)
res["mean_rgb"] = {"train_center": [round(float(v), 3) for v in Xva.mean((0, 2, 3))], "new_center": [round(float(v), 3) for v in Xte.mean((0, 2, 3))]}
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)

# ---- figures ----
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
for name, (cov, a) in curves.items(): ax[0].plot(cov, a, label=name)
ax[0].set_xlabel("coverage (share of tiles the model keeps)"); ax[0].set_ylabel("accuracy on kept tiles"); ax[0].set_title("New center: abstain on least-confident tiles", fontsize=10); ax[0].legend()
for name, net in nets.items():
    p = (logits(net, Xte) / res[name]["temperature"]).softmax(1); conf, pred = p.max(1); xs, ys = [], []
    for lo in np.linspace(0, 1, 11)[:-1]:
        m = (conf > lo) & (conf <= lo + 0.1)
        if m.sum() > 20: xs.append(conf[m].mean().item()); ys.append((pred[m] == yte[m]).float().mean().item())
    ax[1].plot(xs, ys, "o-", label=name)
ax[1].plot([0, 1], [0, 1], "k--", lw=1); ax[1].set_xlabel("confidence"); ax[1].set_ylabel("observed accuracy"); ax[1].set_title("Reliability on the new center (after temperature scaling)", fontsize=10); ax[1].legend()
cmn = cm_base / cm_base.sum(1, keepdims=True); im = ax[2].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax[2].set_xticks(range(9)); ax[2].set_xticklabels(CLASSES, rotation=60, ha="right", fontsize=7); ax[2].set_yticks(range(9)); ax[2].set_yticklabels(CLASSES, fontsize=7)
ax[2].set_title("Baseline confusion on new center (row = truth)", fontsize=10); plt.colorbar(im, ax=ax[2])
plt.tight_layout(); plt.savefig(os.path.join(OUT, "shift_reliability.png"), dpi=150)

fig, ax = plt.subplots(2, 9, figsize=(13, 3.4))
for i in range(9):
    ax[0, i].imshow(Xva[(yva == i).nonzero()[0, 0]].permute(1, 2, 0)); ax[1, i].imshow(Xte[(yte == i).nonzero()[0, 0]].permute(1, 2, 0))
    ax[0, i].set_title(CLASSES[i], fontsize=7)
    for r in (0, 1): ax[r, i].axis("off")
fig.text(0.005, 0.7, "training\ncenter", fontsize=8); fig.text(0.005, 0.25, "new\ncenter", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "example_tiles.png"), dpi=150)
print(json.dumps(res, indent=1))
