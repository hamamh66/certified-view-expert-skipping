import os, json, time, itertools, copy
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

CFG = dict(
    project="CertifiedOvO_LambdaSweep",
    triples=[(0, 1, 2), (3, 4, 5)],      # CIFAR-10 class indices; first triple is primary
    fusion="additive",
    seed=20261209,                       # data splits and bootstrap
    train_seeds=[20261209, 20261210, 20261211],
    lambdas=[0.05, 0.1, 0.25, 0.5],
    w_bits=4, a_bits=8, shift=24,
    n_val=500, n_dev=500,                # per class, taken from the 5000 training images
    batch=128, lr=1e-3,
    max_epochs=40, patience=5, min_delta=1e-3,
    cert_epochs=30, cert_ramp=5,
    n_boot=2000, gate_ratio=0.90, accuracy_margin=0.01, dev_margin=0.005,
    mount_drive=True,
)
IN_COLAB = os.path.isdir("/content")
# On a cluster, data go to scratch when it exists; results stay next to the notebook.
SCRATCH = os.environ.get("SCRATCH")
WORK = "/content" if IN_COLAB else os.path.abspath(".")
DATA_DIR = os.path.join(SCRATCH, "cifar10") if (SCRATCH and not IN_COLAB) else os.path.join(WORK, "data")
OUT_DIR = os.path.join(WORK, "sweep_out"); os.makedirs(OUT_DIR, exist_ok=True)
DRIVE_OUT = None
if IN_COLAB and CFG["mount_drive"]:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        DRIVE_OUT = "/content/drive/MyDrive/Outputs/%s" % CFG["project"]
        os.makedirs(DRIVE_OUT, exist_ok=True)
    except Exception as ex:
        print("Drive not mounted (%s); results stay in %s" % (ex, OUT_DIR))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(CFG["seed"]); np.random.seed(CFG["seed"])
print("device:", DEV, "| working dir:", WORK, "| drive output:", DRIVE_OUT)

def load_cifar():
    from torchvision.datasets import CIFAR10
    tr = CIFAR10(DATA_DIR, train=True, download=True)
    te = CIFAR10(DATA_DIR, train=False, download=True)
    f = lambda d: (np.ascontiguousarray(np.transpose(d.data, (0, 3, 1, 2))), np.array(d.targets))
    return f(tr) + f(te)

Xtr, ytr, Xte, yte = load_cifar()
print("train", Xtr.shape, "test", Xte.shape, Xtr.dtype)

def make_splits(triple):
    rng = np.random.default_rng(CFG["seed"])
    idx = {"train": {}, "val": {}, "dev": {}}
    for c in triple:
        p = rng.permutation(np.where(ytr == c)[0])
        nv, nd = CFG["n_val"], CFG["n_dev"]
        idx["val"][c], idx["dev"][c], idx["train"][c] = p[:nv], p[nv:nv + nd], p[nv + nd:]
    return idx

QW = 2 ** (CFG["w_bits"] - 1) - 1
LA = 2 ** CFG["a_bits"] - 1

def quant_w(w):
    s = w.detach().abs().max().clamp_min(1e-8) / QW
    wq = torch.clamp(torch.round(w / s), -QW, QW) * s
    return w + (wq - w).detach()

class Act(nn.Module):
    """ReLU with a learned saturation level and uniform quantisation (straight-through rounding)."""
    def __init__(self, init=4.0):
        super().__init__(); self.alpha = nn.Parameter(torch.tensor(float(init)))
    def level(self): return self.alpha.abs() + 1e-3
    def forward(self, x):
        a = self.level(); y = torch.minimum(F.relu(x), a); s = a / LA
        return y + (torch.round(y / s) * s - y).detach()

class Expert(nn.Module):
    def __init__(self, fusion):
        super().__init__(); self.fusion = fusion
        self.c1, self.c2 = nn.Conv2d(1, 6, 5), nn.Conv2d(6, 16, 5)
        if fusion == "concat": self.f1, self.f2, self.f3 = nn.Linear(1200, 120), nn.Linear(120, 84), nn.Linear(84, 2)
        else: self.f1, self.f2, self.f3 = nn.Linear(400, 120), nn.Linear(120, 84), nn.Linear(252, 2)
        self.a1, self.a2, self.a3, self.a4 = Act(), Act(), Act(), Act()
    def features(self, x):                      # x: (B,3,32,32) in [0,1] -> (B,3,400)
        B = x.shape[0]; v = x.reshape(B * 3, 1, 32, 32)
        h = F.max_pool2d(self.a1(F.conv2d(v, quant_w(self.c1.weight), self.c1.bias)), 2)
        h = F.max_pool2d(self.a2(F.conv2d(h, quant_w(self.c2.weight), self.c2.bias)), 2)
        return h.reshape(B, 3, 400)
    def hidden(self, f):                        # concat: (B,1200)->(B,84); additive: (B,3,400)->(B,3,84)
        h = self.a3(F.linear(f, quant_w(self.f1.weight), self.f1.bias))
        return self.a4(F.linear(h, quant_w(self.f2.weight), self.f2.bias))
    def head(self, f3):                         # f3: (B,3,400)
        B = f3.shape[0]
        h = self.hidden(f3.reshape(B, 1200)) if self.fusion == "concat" else self.hidden(f3).reshape(B, 252)
        return F.linear(h, quant_w(self.f3.weight), self.f3.bias)
    def forward(self, x): return self.head(self.features(x))
    @staticmethod
    def _aff(lo, hi, lin):
        W = quant_w(lin.weight); Wp, Wn = W.clamp(min=0), W.clamp(max=0)
        return lo @ Wp.T + hi @ Wn.T + lin.bias, hi @ Wp.T + lo @ Wn.T + lin.bias
    def head_box(self, f3, unknown):            # score bounds when view 'unknown' is replaced by its box
        if self.fusion == "additive":
            h = self.hidden(f3); lo, hi = h.clone(), h.clone()
            lo[:, unknown, :] = 0.0; hi[:, unknown, :] = self.a4.level()
            return self._aff(lo.reshape(-1, 252), hi.reshape(-1, 252), self.f3)
        lo, hi = f3.clone(), f3.clone()
        lo[:, unknown, :] = 0.0; hi[:, unknown, :] = self.a2.level()
        B = f3.shape[0]; lo, hi = lo.reshape(B, 1200), hi.reshape(B, 1200)
        lo, hi = self._aff(lo, hi, self.f1); lo, hi = self.a3(lo), self.a3(hi)
        lo, hi = self._aff(lo, hi, self.f2); lo, hi = self.a4(lo), self.a4(hi)
        return self._aff(lo, hi, self.f3)

def to_x(idx_or_arr, src):
    return torch.from_numpy(src[idx_or_arr]).float().div(255.0)

def expert_loss(model, x, y, lam, views):
    f3 = model.features(x); logits = model.head(f3)
    ce = F.cross_entropy(logits, y); wc = torch.zeros((), device=x.device)
    if lam > 0:
        oh = F.one_hot(y, 2).bool()
        for u in views:
            lo, hi = model.head_box(f3, u)
            wc = wc + F.cross_entropy(torch.where(oh, lo, hi), y) / len(views)
    return ce + lam * wc, ce, logits

def train_expert(pair, splits, arm, fusion, seed, lam_full=0.0, init=None, tag=""):
    a, b = pair
    def xy(part):
        i = np.concatenate([splits[part][a], splits[part][b]])
        return to_x(i, Xtr).to(DEV), torch.from_numpy((ytr[i] == b).astype(np.int64)).to(DEV)
    xt, yt = xy("train"); xv, yv = xy("val")
    g = torch.Generator().manual_seed(seed + 17 * a + b)
    torch.manual_seed(seed + 17 * a + b)
    model = Expert(fusion).to(DEV)
    if init is not None: model.load_state_dict(init)
    lam_full = lam_full if arm == "certifiable" else 0.0
    max_ep = CFG["cert_epochs"] if init is not None else CFG["max_epochs"]
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    best, best_state, bad, t0 = float("inf"), None, 0, time.time()
    for ep in range(1, max_ep + 1):
        lam = lam_full * min(1.0, ep / CFG["cert_ramp"]) if lam_full > 0 else 0.0
        model.train(); perm = torch.randperm(len(xt), generator=g).to(DEV); tl = 0.0
        for k in range(0, len(xt), CFG["batch"]):
            j = perm[k:k + CFG["batch"]]
            u = [int(torch.randint(0, 3, (1,), generator=g))]
            loss, _, _ = expert_loss(model, xt[j], yt[j], lam, u)
            opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item() * len(j)
        model.eval()
        with torch.no_grad():
            vl, vce, lg = expert_loss(model, xv, yv, lam_full, [0, 1, 2])
            acc = (lg.argmax(1) == yv).float().mean().item()
        ramping = init is not None and ep < CFG["cert_ramp"]
        sel = vl.item() if lam_full > 0 else vce.item()   # each arm is selected on its own validation objective
        improved = (not ramping) and sel < best - CFG["min_delta"]
        if improved: best, best_state, bad = sel, copy.deepcopy(model.state_dict()), 0
        elif not ramping: bad += 1
        print("  %s %s ep %02d  train %.4f  val %.4f (ce %.4f)  val acc %.3f  %s  [%.0fs]" %
              (tag, arm, ep, tl / len(xt), vl.item(), vce.item(), acc, "*" if improved else " ", time.time() - t0), flush=True)
        if bad >= CFG["patience"]:
            print("  stop: no improvement >= %g for %d epochs" % (CFG["min_delta"], CFG["patience"])); break
    if best_state is None: best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state); model.eval()
    return model

SH = CFG["shift"]

def export_int(model):
    P, s_in = {}, 1.0 / 255.0
    for name, lin, act in [("c1", model.c1, model.a1), ("c2", model.c2, model.a2), ("f1", model.f1, model.a3),
                           ("f2", model.f2, model.a4), ("f3", model.f3, None)]:
        w = lin.weight.detach().double().cpu(); s_w = float(w.abs().max().clamp_min(1e-8)) / QW
        P[name + "_W"] = torch.clamp(torch.round(w / s_w), -QW, QW)
        P[name + "_b"] = torch.round(lin.bias.detach().double().cpu() / (s_in * s_w))
        if act is not None:
            s_a = float(act.level().detach()) / LA
            P[name + "_m"] = int(round(s_in * s_w / s_a * 2 ** SH)); s_in = s_a
    validate_integer_ranges(P)
    return P

def requant(acc, m):                            # acc: float64 tensor holding exact integers
    a = acc.round().to(torch.int64)
    return torch.clamp((a * m + (1 << (SH - 1))) >> SH, 0, LA).to(torch.float64)

def int_features(P, X8, chunk=500):             # X8: uint8 (N,3,32,32) -> float64 integers (N,3,400)
    out = []
    for k in range(0, len(X8), chunk):
        v = torch.from_numpy(X8[k:k + chunk]).to(torch.float64); B = v.shape[0]
        h = F.conv2d(v.reshape(B * 3, 1, 32, 32), P["c1_W"], P["c1_b"])
        assert h.abs().max() < 2 ** 50
        h = F.max_pool2d(requant(h, P["c1_m"]), 2)
        h = F.max_pool2d(requant(F.conv2d(h, P["c2_W"], P["c2_b"]), P["c2_m"]), 2)
        out.append(h.reshape(B, 3, 400))
    return torch.cat(out)

def feature_box(P):
    """Bounds on the 400 features of one view that hold for every 8-bit input (spatially constant input box)."""
    W1, b1 = P["c1_W"], P["c1_b"]
    lo1 = requant(255.0 * W1.clamp(max=0).sum((1, 2, 3)) + b1, P["c1_m"])
    hi1 = requant(255.0 * W1.clamp(min=0).sum((1, 2, 3)) + b1, P["c1_m"])
    W2, b2 = P["c2_W"], P["c2_b"]; sp, sn = W2.clamp(min=0).sum((2, 3)), W2.clamp(max=0).sum((2, 3))
    lo2 = requant(sp @ lo1 + sn @ hi1 + b2, P["c2_m"]); hi2 = requant(sp @ hi1 + sn @ lo1 + b2, P["c2_m"])
    return lo2.repeat_interleave(25), hi2.repeat_interleave(25)

def _aff_int(lo, hi, W, b):
    Wp, Wn = W.clamp(min=0), W.clamp(max=0)
    return lo @ Wp.T + hi @ Wn.T + b, hi @ Wp.T + lo @ Wn.T + b

def _hidden_int(P, lo, hi):
    lo, hi = _aff_int(lo, hi, P["f1_W"], P["f1_b"]); lo, hi = requant(lo, P["f1_m"]), requant(hi, P["f1_m"])
    lo, hi = _aff_int(lo, hi, P["f2_W"], P["f2_b"]); return requant(lo, P["f2_m"]), requant(hi, P["f2_m"])

def vote_status(P, feat, known, box):
    """Certified vote of one expert when only the views in 'known' are computed: 0, 1, or -1 (not certified)."""
    N = feat.shape[0]
    if P["f1_W"].shape[1] == 400:                # additive fusion: each view has its own 84-vector
        lo, hi = _hidden_int(P, feat, feat); blo, bhi = _hidden_int(P, box[0].unsqueeze(0), box[1].unsqueeze(0))
        lo, hi = lo.clone(), hi.clone()
        for u in range(3):
            if u not in known: lo[:, u, :], hi[:, u, :] = blo[0], bhi[0]
        lo, hi = lo.reshape(N, 252), hi.reshape(N, 252)
    else:
        lo, hi = feat.clone(), feat.clone()
        for u in range(3):
            if u not in known: lo[:, u, :], hi[:, u, :] = box[0], box[1]
        lo, hi = _hidden_int(P, lo.reshape(N, 1200), hi.reshape(N, 1200))
    d = (P["f3_W"][1] - P["f3_W"][0]).unsqueeze(0); db = P["f3_b"][1] - P["f3_b"][0]
    dlo, dhi = _aff_int(lo, hi, d, db)
    st = torch.full((N,), -1, dtype=torch.int64)
    st[dlo[:, 0] > 0] = 1; st[dhi[:, 0] <= 0] = 0
    return st.numpy()

SUBSETS = [s for r in (1, 2, 3) for s in itertools.combinations(range(3), r)]

def all_status(P, X8):
    feat = int_features(P, X8); box = feature_box(P)
    status = {s: vote_status(P, feat, s, box) for s in SUBSETS}
    full = (0, 1, 2)
    direct = full_votes(P, feat)
    if not np.array_equal(status[full], direct):
        raise AssertionError("Full interval vote disagrees with direct integer evaluation")
    status[full] = direct
    return status

def validate_integer_ranges(P):
    # Every input to a linear layer is in [0, LA]. Absolute sums also bound
    # intermediates during any reduction order and during interval propagation.
    for layer in ("c1", "c2", "f1", "f2", "f3"):
        weights, bias = P[layer + "_W"], P[layer + "_b"]
        if not torch.isfinite(weights).all() or not torch.isfinite(bias).all():
            raise ValueError(f"{layer}: non-finite export")
        magnitude = LA * int(weights.abs().reshape(len(weights), -1).sum(1).max()) + int(bias.abs().max())
        if magnitude >= 2 ** 52:
            raise OverflowError(f"{layer}: exceeds exact binary64 arithmetic budget")
        if layer != "f3":
            multiplier = P[layer + "_m"]
            if not (0 <= multiplier < 2 ** 63 and magnitude * multiplier + (1 << (SH - 1)) < 2 ** 63):
                raise OverflowError(f"{layer}: signed int64 requantisation may overflow")


def full_votes(P, features):
    """Direct full evaluation with two score rows and a first-class tie rule."""
    x = features if P["f1_W"].shape[1] == 400 else features.flatten(1)
    for layer in ("f1", "f2"):
        x = requant(F.linear(x, P[layer + "_W"], P[layer + "_b"]), P[layer + "_m"])
    logits = F.linear(x.flatten(1), P["f3_W"], P["f3_b"])
    return logits.argmax(dim=1).numpy()


COSTS = {"concat": (117600 + 240000 + 48000, 10080 + 84, 2 * (10080 + 84)),
         "additive": (117600 + 240000 + 48000 + 10080 + 84, 0, 0)}
def set_cost(fusion):
    global C_TILE, C_FINISH, C_CHECK, C_FULL
    C_TILE, C_FINISH, C_CHECK = COSTS[fusion]; C_FULL = 3 * (3 * C_TILE + C_FINISH)
set_cost("concat")
REVIEW = 3

def _out(v):                                     # v: votes of experts 0,1,2
    cnt = [0, 0, 0]
    cnt[0 if v[0] == 0 else 1] += 1; cnt[1 if v[1] == 0 else 2] += 1; cnt[0 if v[2] == 0 else 2] += 1
    return cnt.index(2) if 2 in cnt else REVIEW

CERT = np.full((3, 3, 3), -1, dtype=np.int64)    # index = status + 1
for s in itertools.product((-1, 0, 1), repeat=3):
    outs = {_out(v) for v in itertools.product(*[((0, 1) if x < 0 else (x,)) for x in s])}
    if len(outs) == 1: CERT[s[0] + 1, s[1] + 1, s[2] + 1] = outs.pop()

def need_and_vote(status, order):
    """Number of views (1..3) after which the vote is certified when views are computed in 'order'."""
    N = len(status[(0,)]); need = np.full(N, 3); vote = status[(0, 1, 2)].copy()
    for j in (2, 1):
        st = status[tuple(sorted(order[:j]))]; m = st >= 0
        need[m] = j
    return need, vote

def simulate(tiles, needs, votes, view_cert=True, ens_stop=True):
    N = len(votes[0]); cost = np.zeros(N); done = np.zeros(N, bool); out = np.full(N, -1)
    st = np.full((3, N), -1); cnt = [0, 0, 0]
    for e in tiles:
        cnt[e] += 1; j = cnt[e]
        active = (~done) & (st[e] < 0)
        cost[active] += C_TILE + (C_FINISH if j == 3 else (C_CHECK if view_cert else 0))
        nd = needs[e] if view_cert else np.full(N, 3)
        newly = active & (nd <= j); st[e][newly] = votes[e][newly]
        if ens_stop or sum(cnt) == 9:
            o = CERT[st[0] + 1, st[1] + 1, st[2] + 1]
            fin = (~done) & (o >= 0) & (True if ens_stop else (st.min(0) >= 0))
            out[fin] = o[fin]; done |= fin
    assert done.all()
    return cost, out

def schedules():
    for eo in itertools.permutations(range(3)):
        yield ("depth", eo), [e for e in eo for _ in range(3)]
        yield ("breadth", eo), [e for _ in range(3) for e in eo]

def tune(status3, view_cert, ens_stop):
    best = None
    vorders = list(itertools.permutations(range(3))) if view_cert else [(0, 1, 2)]
    for vo in vorders:
        nv = [need_and_vote(status3[e], vo) for e in range(3)]
        needs, votes = [x[0] for x in nv], [x[1] for x in nv]
        for key, tiles in schedules():
            if not view_cert and key[0] == "breadth": continue
            c, _ = simulate(tiles, needs, votes, view_cert, ens_stop)
            if best is None or c.mean() < best[0]: best = (c.mean(), vo, key, tiles)
    return best[1:]

def run(policy, status3, view_cert, ens_stop):
    vo, key, tiles = policy
    nv = [need_and_vote(status3[e], vo) for e in range(3)]
    return simulate(tiles, [x[0] for x in nv], [x[1] for x in nv], view_cert, ens_stop)

def bootstrap(num, den, labels, ratio=True, n=CFG["n_boot"]):
    rng = np.random.default_rng(CFG["seed"])
    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    values = []
    for _ in range(n):
        i = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        a, b = num[i].mean(), den[i].mean()
        values.append(a / b if ratio else a - b)
    return [float(x) for x in np.percentile(values, [2.5, 97.5])]


def reference_output(votes):
    first, second, third = votes
    counts = np.stack(((first == 0).astype(int) + (third == 0),
                       (first == 1).astype(int) + (second == 0),
                       (second == 1).astype(int) + (third == 1)))
    return np.where(counts.max(0) == 2, counts.argmax(0), REVIEW)


PAIRS = lambda t: [(t[0], t[1]), (t[1], t[2]), (t[0], t[2])]
FUSION = CFG["fusion"]; set_cost(FUSION)
ARR = ["correct_dev", "correct_te", "comb_dev", "vote_dev", "comb_te", "vote_te", "y_dev", "y_te"]

def key_name(triple, seed, arm, lam):
    return "t%s_s%d_%s%s" % ("".join(map(str, triple)), seed, arm, ("_lam%g" % lam) if arm == "certifiable" else "")

def replay(models, triple):
    """Integer replay of one ensemble on the development and test splits."""
    splits = make_splits(triple)
    dev_i = np.concatenate([splits["dev"][c] for c in triple]); te_i = np.where(np.isin(yte, triple))[0]
    y_dev = np.array([triple.index(c) for c in ytr[dev_i]]); y_te = np.array([triple.index(c) for c in yte[te_i]])
    Ps = [export_int(m) for m in models]
    st = {"dev": [all_status(P, Xtr[dev_i]) for P in Ps], "te": [all_status(P, Xte[te_i]) for P in Ps]}
    full = (0, 1, 2); out, unsound = {}, 0
    for part in ("dev", "te"):
        votes = [st[part][e][full] for e in range(3)]; out[part] = reference_output(votes)
        unsound += sum(int(((st[part][e][s] >= 0) & (st[part][e][s] != votes[e])).sum()) for e in range(3) for s in SUBSETS)
    vote_pol = tune(st["dev"], False, True); comb_pol, vc = tune(st["dev"], True, True), True
    if run(vote_pol, st["dev"], False, True)[0].mean() <= run(comb_pol, st["dev"], True, True)[0].mean(): comb_pol, vc = vote_pol, False
    res = dict(y_dev=y_dev, y_te=y_te, correct_dev=(out["dev"] == y_dev).astype(np.float32), correct_te=(out["te"] == y_te).astype(np.float32))
    mism = unsound
    for part in ("dev", "te"):
        cv, ov = run(vote_pol, st[part], False, True); cc, oc = run(comb_pol, st[part], vc, True)
        res["vote_" + part], res["comb_" + part] = (cv / C_FULL).astype(np.float32), (cc / C_FULL).astype(np.float32)
        mism += int((ov != out[part]).sum()) + int((oc != out[part]).sum())
    meta = dict(mismatches=mism, uses_view_certificates=bool(vc),
                policy=dict(view_order=list(comb_pol[0]), mode=comb_pol[1][0], expert_order=list(comb_pol[1][1])),
                cert_after_1=float(np.mean([(st["te"][e][(v,)] >= 0).mean() for e in range(3) for v in range(3)])),
                cert_after_2=float(np.mean([(st["te"][e][s] >= 0).mean() for e in range(3) for s in SUBSETS if len(s) == 2])),
                review_rate=float((out["te"] == REVIEW).mean()), acc3=float(res["correct_te"].mean()),
                comb_rel=float(res["comb_te"].mean()), vote_rel=float(res["vote_te"].mean()))
    return res, meta

def store(name, res, meta):
    np.savez_compressed(os.path.join(OUT_DIR, name + ".npz"), **{k: res[k] for k in ARR})
    json.dump(meta, open(os.path.join(OUT_DIR, name + ".json"), "w"))
    if DRIVE_OUT:
        for ext in (".npz", ".json"): shutil.copy(os.path.join(OUT_DIR, name + ext), DRIVE_OUT)

def load(name):
    for d in (OUT_DIR, DRIVE_OUT):
        if d and os.path.exists(os.path.join(d, name + ".npz")) and os.path.exists(os.path.join(d, name + ".json")):
            z = np.load(os.path.join(d, name + ".npz")); return {k: z[k] for k in ARR}, json.load(open(os.path.join(d, name + ".json")))
    return None

import shutil
DATA, META = {}, {}
jobs = [(t, s) for t in CFG["triples"] for s in CFG["train_seeds"]]
for n, (triple, seed) in enumerate(jobs, 1):
    names = {("matched_ft", None): key_name(triple, seed, "matched_ft", None)}
    names.update({("certifiable", lam): key_name(triple, seed, "certifiable", lam) for lam in CFG["lambdas"]})
    todo = [k for k, nm in names.items() if load(nm) is None]
    print("=== job %d/%d: triple %s seed %d | %d of %d ensembles to train" % (n, len(jobs), triple, seed, len(todo), len(names)), flush=True)
    if todo:
        splits = make_splits(triple); base = []
        for e, pair in enumerate(PAIRS(triple)):
            base.append(train_expert(pair, splits, "standard", FUSION, seed, tag="%s s%d e%d" % (triple, seed, e)))
        for arm, lam in todo:
            models = [train_expert(pair, splits, arm, FUSION, seed, lam_full=(lam or 0.0), init=base[e].state_dict(),
                                   tag="%s s%d e%d%s" % (triple, seed, e, "" if lam is None else " lam=%g" % lam))
                      for e, pair in enumerate(PAIRS(triple))]
            res, meta = replay(models, triple); store(names[(arm, lam)], res, meta)
            print("  stored %s | acc3 %.3f  combined %.3f  vote-only %.3f  certified after 2 views %.3f  mismatches %d" %
                  (names[(arm, lam)], meta["acc3"], meta["comb_rel"], meta["vote_rel"], meta["cert_after_2"], meta["mismatches"]), flush=True)
    for k, nm in names.items():
        DATA[(triple, seed) + k], META[(triple, seed) + k] = load(nm)
print("all ensembles available:", len(DATA))

import pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def pooled(triple, lam, part):
    """Seed-averaged per-image arrays for one weight, paired with the matched control of the same seed."""
    S = CFG["train_seeds"]
    c = np.mean([DATA[(triple, s, "certifiable", lam)]["correct_" + part] for s in S], 0)
    m = np.mean([DATA[(triple, s, "matched_ft", None)]["correct_" + part] for s in S], 0)
    comb = np.mean([DATA[(triple, s, "certifiable", lam)]["comb_" + part] for s in S], 0)
    vote = np.mean([DATA[(triple, s, "certifiable", lam)]["vote_" + part] for s in S], 0)
    return c, m, comb, vote, DATA[(triple, S[0], "matched_ft", None)]["y_" + part]

ROWS = []
for triple in CFG["triples"]:
    rows = []
    for lam in CFG["lambdas"]:
        r = dict(triple=str(tuple(triple)), lam=lam)
        for part in ("dev", "te"):
            c, m, comb, vote, y = pooled(triple, lam, part)
            r["ratio_" + part] = float(comb.mean() / vote.mean()); r["delta_" + part] = float((c - m).mean())
            if part == "te":
                r["ratio_ci"] = bootstrap(comb, vote, y); r["delta_ci"] = bootstrap(c, m, y, ratio=False)
                r["comb_rel"] = float(comb.mean()); r["acc3"] = float(c.mean()); r["acc3_matched"] = float(m.mean())
        S = CFG["train_seeds"]
        per = [(DATA[(triple, s, "certifiable", lam)], DATA[(triple, s, "matched_ft", None)]) for s in S]
        r["delta_by_seed"] = [float((a["correct_te"] - b["correct_te"]).mean()) for a, b in per]
        r["ratio_by_seed"] = [float(a["comb_te"].mean() / a["vote_te"].mean()) for a, _ in per]
        r["cert_after_2"] = float(np.mean([META[(triple, s, "certifiable", lam)]["cert_after_2"] for s in S]))
        r["mismatches"] = int(sum(META[(triple, s, a, l)]["mismatches"] for s in S for a, l in (("certifiable", lam), ("matched_ft", None))))
        rows.append(r)
    ok = [r for r in rows if r["delta_dev"] >= -CFG["dev_margin"]]
    chosen = min(ok, key=lambda r: r["ratio_dev"])["lam"] if ok else None
    for r in rows:
        r["selected"] = bool(r["lam"] == chosen)
        r["cost_gate"] = bool(r["mismatches"] == 0 and r["ratio_te"] <= CFG["gate_ratio"] and r["ratio_ci"][1] < 1.0)
        r["accuracy_guard"] = bool(r["delta_ci"][0] >= -CFG["accuracy_margin"])
        r["joint_pass"] = bool(r["cost_gate"] and r["accuracy_guard"])
    print("triple %s: weight selected on the development split: %s" % (triple, chosen))
    ROWS += rows

df = pd.DataFrame([{**{k: r[k] for k in ("triple", "lam", "selected", "ratio_dev", "delta_dev", "ratio_te", "delta_te", "cert_after_2",
                                         "acc3", "acc3_matched", "comb_rel", "mismatches", "cost_gate", "accuracy_guard", "joint_pass")},
                    "ratio_lo": r["ratio_ci"][0], "ratio_hi": r["ratio_ci"][1], "delta_lo": r["delta_ci"][0], "delta_hi": r["delta_ci"][1],
                    "delta_seed_min": min(r["delta_by_seed"]), "delta_seed_max": max(r["delta_by_seed"])} for r in ROWS])
print(df.round(4).to_string(index=False))
json.dump(dict(config=CFG, rows=ROWS, per_ensemble={"|".join(map(str, k)): v for k, v in META.items()}),
          open(os.path.join(OUT_DIR, "sweep_results.json"), "w"), indent=1)
df.to_csv(os.path.join(OUT_DIR, "sweep_summary.csv"), index=False)
with open(os.path.join(OUT_DIR, "sweep_rows.tex"), "w") as f:
    for r in ROWS:
        f.write("%s & %g & %.1f & %.3f [%.3f, %.3f] & %+.2f [%+.2f, %+.2f] & %+.2f to %+.2f & %s & %s %s\n" % (
            r["triple"], r["lam"], 100 * r["cert_after_2"], r["ratio_te"], r["ratio_ci"][0], r["ratio_ci"][1],
            100 * r["delta_te"], 100 * r["delta_ci"][0], 100 * r["delta_ci"][1], 100 * min(r["delta_by_seed"]), 100 * max(r["delta_by_seed"]),
            "yes" if r["selected"] else "", "Pass" if r["joint_pass"] else "Fail", chr(92) * 2))

fig, ax = plt.subplots(figsize=(7.2, 4.4))
for triple, mk in zip(CFG["triples"], ("o", "s")):
    rr = [r for r in ROWS if r["triple"] == str(tuple(triple))]
    x = [100 * r["delta_te"] for r in rr]; yv = [r["ratio_te"] for r in rr]
    ax.errorbar(x, yv, xerr=[[100 * (r["delta_te"] - r["delta_ci"][0]) for r in rr], [100 * (r["delta_ci"][1] - r["delta_te"]) for r in rr]],
                marker=mk, capsize=3, label="triple %s" % (tuple(triple),))
    for r, xx, yy in zip(rr, x, yv): ax.annotate("%g%s" % (r["lam"], "*" if r["selected"] else ""), (xx, yy), textcoords="offset points", xytext=(5, 5), fontsize=8)
ax.axvline(-100 * CFG["accuracy_margin"], color="k", ls=":", lw=0.8); ax.axhline(CFG["gate_ratio"], color="k", ls=":", lw=0.8)
ax.set_xlabel("accuracy difference versus matched control (percentage points, 95% interval)")
ax.set_ylabel("combined cost / vote-only cost"); ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "sweep_curve.png"), dpi=200)
print("results in", OUT_DIR)
