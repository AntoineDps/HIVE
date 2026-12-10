import json
import logging
import time
from pathlib import Path

import numpy as np

from source.classes.Normalizer import NORMALIZATIONS, fit_signal_normalizers, signal_of

"""
# -------------------------------------------------------------------------
# Name:            NN.py
# Description:     Neural network surrogate learner (PyTorch), same contract
#                   as Narx (fit, predict, predict_one, save, load, info,
#                   HYPERPARAMETERS): maps the regressor phi(k) (Regressor
#                   layout) to the learned output.
#                     mlp    : n_layers hidden layers of n_units
#                     resnet : input layer, n_layers residual blocks
#                              h + W2 act(W1 act(h)), output layer
#                     tcn    : phi rearranged as a sequence (channel = signal,
#                              position = lag, zero where a signal has no
#                              lag), n_layers residual dilated convolutions
#                              (dilation dilation_base^i, kernel_size,
#                              n_units channels), flattened, output layer
#                   n_run networks of one hyperparameter set are trained
#                   together as an ensemble (weights with a leading run
#                   dimension, each run its own initialisation and
#                   mini-batch order): on the GPU when the whole ensemble
#                   fits in its free memory, else on the CPU. Adam / AdamW,
#                   optional per-run gradient clipping, learning rate
#                   scheduler, early stopping per run on the validation
#                   loss (best weights kept). select(r) chooses the run used
#                   by predict; keep(r) drops the others (delivered model).
#                   Normalisation: one normaliser per signal (Normalizer),
#                   output included. torch is imported on first use only.
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    12/2026
# Project:         wec_modeling_benchmark
# -------------------------------------------------------------------------
"""

log = logging.getLogger(__name__)

NETWORKS = ("mlp", "resnet", "tcn")
ACTIVATIONS = ("tanh", "relu", "gelu", "silu", "mish")
OPTIMIZERS = ("adam", "adamw")
SCHEDULERS = ("none", "step", "exponential", "cosine", "plateau", "onecycle")
LOSSES = ("mse", "huber")
GPU_MEMORY_FRACTION = 0.8  # of the free GPU memory the ensemble may use
EVAL_CHUNK = 8192  # rows per forward pass outside training

_T = {}  # torch and the module classes, built on first use


def _torch():
    """Import torch and define the ensemble modules (once)."""
    if _T:
        return _T
    import torch
    import torch.nn.functional as F
    from torch import nn

    # full float32 on the GPU (no TF32 in convolutions / matmuls): training
    # and simulation (CPU) give the same outputs
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    class ELinear(nn.Module):
        """R independent linear layers: x (R, B, i) -> (R, B, o)."""

        def __init__(self, R, i, o):
            super().__init__()
            b = 1 / np.sqrt(i)  # nn.Linear default initialisation
            self.weight = nn.Parameter(torch.empty(R, i, o).uniform_(-b, b))
            self.bias = nn.Parameter(torch.empty(R, 1, o).uniform_(-b, b))

        def forward(self, x):
            return torch.baddbmm(self.bias, x, self.weight)

    class EConv(nn.Module):
        """R independent 1-D convolutions ('same' length): x (R, B, C, L)."""

        def __init__(self, R, ci, co, k, d):
            super().__init__()
            b = 1 / np.sqrt(ci * k)
            self.R, self.d = R, d
            self.weight = nn.Parameter(torch.empty(R, co, ci, k).uniform_(-b, b))
            self.bias = nn.Parameter(torch.empty(R, co).uniform_(-b, b))

        def forward(self, x):
            R, B, C, L = x.shape
            y = F.conv1d(x.permute(1, 0, 2, 3).reshape(B, R * C, L),
                         self.weight.reshape(R * self.weight.shape[1], C, -1),
                         self.bias.reshape(-1), padding="same", dilation=self.d, groups=R)
            return y.reshape(B, R, -1, L).permute(1, 0, 2, 3)

    acts = {"tanh": nn.Tanh, "relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "mish": nn.Mish}

    class Net(nn.Module):
        """Ensemble network: x (R, B, F) -> (R, B)."""

        def __init__(self, R, n_in, spec, layout=None):
            super().__init__()
            self.kind = spec["network"]
            self.act = acts[spec["activation"]]()
            self.drop = nn.Dropout(spec["dropout"] or 0.0)
            L, W = spec["n_layers"], spec["n_units"]
            if self.kind == "mlp":
                sizes = [n_in] + [W] * L
                self.layers = nn.ModuleList(ELinear(R, a, b) for a, b in zip(sizes[:-1], sizes[1:]))
                self.out = ELinear(R, sizes[-1], 1)
            elif self.kind == "resnet":
                self.inp = ELinear(R, n_in, W)
                self.blocks = nn.ModuleList(
                    nn.ModuleList([ELinear(R, W, W), ELinear(R, W, W)]) for _ in range(L))
                self.out = ELinear(R, W, 1)
            else:  # tcn
                C, Lw = layout["n_channels"], layout["length"]
                self.register_buffer("idx", torch.as_tensor(layout["index"], dtype=torch.long))
                self.C, self.Lw = C, Lw
                k, base = spec["kernel_size"], spec["dilation_base"]
                self.inp = EConv(R, C, W, 1, 1)
                self.blocks = nn.ModuleList(
                    nn.ModuleList([EConv(R, W, W, k, base ** i), EConv(R, W, W, k, base ** i)])
                    for i in range(L))
                self.out = ELinear(R, W * Lw, 1)

        def forward(self, x):
            if self.kind == "mlp":
                for lay in self.layers:
                    x = self.drop(self.act(lay(x)))
                return self.out(x)[..., 0]
            if self.kind == "resnet":
                h = self.inp(x)
                for a, b in self.blocks:
                    h = h + self.drop(b(self.act(a(self.act(h)))))
                return self.out(self.act(h))[..., 0]
            R, B, _ = x.shape  # tcn: scatter phi into (channel, position)
            seq = x.new_zeros(R, B, self.C * self.Lw)
            seq[..., self.idx] = x
            h = self.inp(seq.reshape(R, B, self.C, self.Lw))
            for a, b in self.blocks:
                h = h + self.drop(b(self.act(a(self.act(h)))))
            return self.out(self.act(h).reshape(R, B, -1))[..., 0]

    _T.update(torch=torch, F=F, nn=nn, Net=Net)
    return _T


def tcn_layout(feature_names: list) -> dict:
    """phi entry j -> flat index channel * length + position (position = lag
    offset + largest past lag), for the tcn sequence."""
    sigs = list(dict.fromkeys(signal_of(n) for n in feature_names))
    offs = []
    for n in feature_names:
        inside = n.split("(", 1)[1].rstrip(")")  # 'k', 'k-3', 'k+2'
        offs.append(int(inside[1:]) if len(inside) > 1 else 0)
    p, f = -min(offs + [0]), max(offs + [0])
    length = p + f + 1
    index = [sigs.index(signal_of(n)) * length + o + p for n, o in zip(feature_names, offs)]
    return {"n_channels": len(sigs), "length": length, "index": index}


class NN:
    """
    Neural network surrogate (see the module header).

    Parameters
    ----------
    normalization : NORMALIZATIONS
    feature_names : names of the phi entries (Regressor.feature_names)
    output        : signal of the output (its normaliser)
    **specific    : the keys of HYPERPARAMETERS
    """

    name = "nn"
    # model-specific hyperparameters (input "hyperparameter.specific"), all
    # required: allowed values (None: any value, checked in __init__)
    HYPERPARAMETERS = {
        "network": NETWORKS,
        "n_layers": None,
        "n_units": None,
        "kernel_size": None,
        "dilation_base": None,
        "activation": ACTIVATIONS,
        "dropout": None,
        "optimizer": OPTIMIZERS,
        "learning_rate": None,
        "weight_decay": None,
        "batch_size": None,
        "max_epochs": None,
        "patience": None,
        "grad_clip": None,
        "scheduler": SCHEDULERS,
        "scheduler_gamma": None,
        "scheduler_step": None,
        "min_lr": None,
        "loss": LOSSES,
        "n_run": None,
        "seed": None,
    }

    def __init__(self, normalization: str, feature_names: list, output: str = "y", **specific):
        missing = set(self.HYPERPARAMETERS) - set(specific)
        unknown = set(specific) - set(self.HYPERPARAMETERS)
        if missing or unknown:
            raise ValueError(f"nn: missing {sorted(missing) or 'none'}, unknown {sorted(unknown) or 'none'}")
        for k, allowed in self.HYPERPARAMETERS.items():
            if allowed is not None and specific[k] not in allowed:
                raise ValueError(f"nn: {k} must be one of {allowed}, got {specific[k]!r}")
        if normalization not in NORMALIZATIONS:
            raise ValueError(f"nn: normalization must be one of {NORMALIZATIONS}, got {normalization!r}")
        s = dict(specific)
        for k in ("n_layers", "n_units", "batch_size", "max_epochs", "patience", "n_run", "seed"):
            if not isinstance(s[k], int) or s[k] < (0 if k in ("seed", "n_layers") else 1):
                raise ValueError(f"nn: {k} must be a positive integer, got {s[k]!r}")
        if s["network"] == "tcn":
            for k in ("kernel_size", "dilation_base"):
                if not isinstance(s[k], int) or s[k] < 1:
                    raise ValueError(f"nn tcn: {k} must be a positive integer, got {s[k]!r}")
        if s["scheduler"] in ("step", "exponential", "plateau") and not s["scheduler_gamma"]:
            raise ValueError(f"nn: scheduler {s['scheduler']} needs scheduler_gamma")
        if s["scheduler"] in ("step", "plateau") and not s["scheduler_step"]:
            raise ValueError(f"nn: scheduler {s['scheduler']} needs scheduler_step (epochs)")
        self.spec = s
        self.normalization = normalization
        self.feature_names = list(feature_names)
        self.output = output
        self.layout = tcn_layout(self.feature_names) if s["network"] == "tcn" else None
        self.n_runs = s["n_run"]
        self.active = 0
        self.net = None
        self.device = "cpu"
        self.history = {}  # per run: train / val loss per epoch
        self.info = {}
        self._cpu = {}  # run -> single-run CPU copy for predict_one

    # %% SIZE

    def n_params(self) -> int:
        """Parameters of one network."""
        if self.net is None:
            return 0
        return int(sum(p.numel() for p in self.net.parameters()) // self.n_runs)

    @staticmethod
    def check_size(n_rows: int, n_features: int, **specific):
        """No size limit (the device is chosen in fit)."""
        return None

    def _bytes(self, n_rows: int, n_val: int) -> int:
        """Rough memory of training the whole ensemble (float32)."""
        s, R, F = self.spec, self.n_runs, len(self.feature_names)
        width = s["n_units"] * (self.layout["length"] if self.layout else 1)
        n_act = (s["n_layers"] * (2 if s["network"] != "mlp" else 1) + 2) * width
        params = self.n_params() * R * 5  # weights, grads, two Adam moments, best copy
        acts = R * s["batch_size"] * (n_act * 3 + F)
        evals = R * min(n_val, EVAL_CHUNK) * (width * 2 + F)
        data = (n_rows + n_val) * (F + 1)
        return 4 * (params + acts + evals + data)

    # %% FIT

    def _normalize(self, Phi):
        return ((np.asarray(Phi, dtype=float) - self.shift) / self.scale).astype(np.float32)

    def fit(self, Phi, y, val=None):
        """Train the n_run networks together (see the module header). val:
        (Phi, y) of the validation split, for early stopping."""
        T = _torch()
        torch = T["torch"]
        s = self.spec
        t0 = time.perf_counter()
        nz = fit_signal_normalizers(self.normalization, self.feature_names, self.output, Phi, y)
        self.normalizers = nz["normalizers"]
        self.shift, self.scale = nz["shift"], nz["scale"]
        self.y_shift, self.y_scale = nz["y_shift"], nz["y_scale"]
        X = self._normalize(Phi)
        Y = ((np.asarray(y, dtype=float) - self.y_shift) / self.y_scale).astype(np.float32)
        if val is None or len(val[1]) == 0:
            raise ValueError("nn: fit needs validation data (early stopping)")
        Xv = self._normalize(val[0])
        Yv = ((np.asarray(val[1], dtype=float) - self.y_shift) / self.y_scale).astype(np.float32)

        torch.manual_seed(s["seed"])
        R = self.n_runs
        self.net = T["Net"](R, X.shape[1], s, self.layout)
        need = self._bytes(len(X), len(Xv))
        dev = "cpu"
        if torch.cuda.is_available():
            free = torch.cuda.mem_get_info()[0]
            if need < GPU_MEMORY_FRACTION * free:
                dev = "cuda"
            else:
                log.info("nn: ensemble needs ~%.0f MB > %.0f %% of free GPU memory (%.0f MB): CPU",
                         need / 2**20, GPU_MEMORY_FRACTION * 100, free / 2**20)
        self.device = dev
        net = self.net.to(dev)
        Xt, Yt = torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev)
        Xvt, Yvt = torch.from_numpy(Xv).to(dev), torch.from_numpy(Yv).to(dev)
        gen = torch.Generator(device=dev).manual_seed(s["seed"])

        opt_cls = torch.optim.Adam if s["optimizer"] == "adam" else torch.optim.AdamW
        opt = opt_cls(net.parameters(), lr=s["learning_rate"], weight_decay=s["weight_decay"] or 0.0)
        n_batch = int(np.ceil(len(X) / s["batch_size"]))
        sched = self._scheduler(opt, n_batch)
        loss_fn = (lambda p, t: (p - t) ** 2) if s["loss"] == "mse" else (
            lambda p, t: T["F"].huber_loss(p, t, reduction="none", delta=1.0))

        best = torch.full((R,), float("inf"), device=dev)
        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        best_epoch = np.zeros(R, dtype=int)
        wait = np.zeros(R, dtype=int)
        hist_tr, hist_va = [], []
        for epoch in range(s["max_epochs"]):
            net.train()
            perm = torch.stack([torch.randperm(len(X), generator=gen, device=dev) for _ in range(R)])
            tr = torch.zeros(R, device=dev)
            for b in range(n_batch):
                idx = perm[:, b * s["batch_size"]:(b + 1) * s["batch_size"]]
                loss_r = loss_fn(net(Xt[idx]), Yt[idx]).mean(dim=1)
                opt.zero_grad(set_to_none=True)
                loss_r.sum().backward()  # runs independent: gradients separate
                if s["grad_clip"]:
                    self._clip(s["grad_clip"])
                opt.step()
                if s["scheduler"] == "onecycle":
                    sched.step()
                tr += loss_r.detach() * idx.shape[1]
            va = self._eval_loss(Xvt, Yvt, loss_fn)
            hist_tr.append((tr / len(X)).cpu().numpy())
            hist_va.append(va.cpu().numpy())
            better = va < best
            if bool(better.any()):
                best = torch.where(better, va, best)
                sd = net.state_dict()
                for k in best_state:
                    if sd[k].dim() and sd[k].shape[0] == R:
                        best_state[k][better] = sd[k][better].detach()
            b_np = better.cpu().numpy()
            best_epoch[b_np] = epoch
            wait = np.where(b_np, 0, wait + 1)
            if s["scheduler"] in ("step", "exponential", "cosine"):
                sched.step()
            elif s["scheduler"] == "plateau":
                sched.step(float(va.mean()))
            if (wait >= s["patience"]).all():
                break
        net.load_state_dict(best_state)
        net.eval()
        self.history = {"train": np.array(hist_tr).T.tolist(), "val": np.array(hist_va).T.tolist()}
        self.info = {
            "n_params": self.n_params(),
            "n_samples": int(len(X)),
            "n_run": R,
            "epochs": len(hist_tr),
            "best_epoch_mean": float(best_epoch.mean()),
            "device": dev,
            "fit_time": time.perf_counter() - t0,
            "val_loss_runs": best.cpu().numpy().tolist(),
        }
        self._cpu = {}
        return self

    def _scheduler(self, opt, n_batch):
        torch = _torch()["torch"]
        s = self.spec
        lr = torch.optim.lr_scheduler
        kind = s["scheduler"]
        if kind == "step":
            return lr.StepLR(opt, step_size=s["scheduler_step"], gamma=s["scheduler_gamma"])
        if kind == "exponential":
            return lr.ExponentialLR(opt, gamma=s["scheduler_gamma"])
        if kind == "cosine":
            return lr.CosineAnnealingLR(opt, T_max=s["max_epochs"], eta_min=s["min_lr"] or 0.0)
        if kind == "plateau":  # on the mean validation loss of the runs
            return lr.ReduceLROnPlateau(opt, factor=s["scheduler_gamma"], patience=s["scheduler_step"],
                                        min_lr=s["min_lr"] or 0.0)
        if kind == "onecycle":  # peak = learning_rate, per mini-batch
            return lr.OneCycleLR(opt, max_lr=s["learning_rate"], total_steps=s["max_epochs"] * n_batch)
        return None

    def _clip(self, max_norm: float):
        """Gradient clipping per run (norm over that run's parameters)."""
        torch = _torch()["torch"]
        grads = [p.grad for p in self.net.parameters() if p.grad is not None]
        sq = sum(g.reshape(self.n_runs, -1).pow(2).sum(dim=1) for g in grads)
        f = (max_norm / (sq.sqrt() + 1e-12)).clamp(max=1.0)
        for g in grads:
            g.mul_(f.reshape(-1, *([1] * (g.dim() - 1))))

    def _forward_all(self, X):
        """(R, n) outputs of the ensemble, normalised units, in chunks."""
        torch = _torch()["torch"]
        out = []
        with torch.inference_mode():
            for i in range(0, X.shape[0], EVAL_CHUNK):
                xb = X[i:i + EVAL_CHUNK]
                out.append(self.net(xb.unsqueeze(0).expand(self.n_runs, -1, -1)))
        return torch.cat(out, dim=1)

    def _eval_loss(self, Xt, Yt, loss_fn):
        self.net.eval()
        return loss_fn(self._forward_all(Xt), Yt.unsqueeze(0)).mean(dim=1)

    # %% PREDICT

    def select(self, r: int):
        """Run used by predict / predict_one."""
        if not 0 <= r < self.n_runs:
            raise ValueError(f"nn: run {r} out of {self.n_runs}")
        self.active = r

    def predict(self, Phi):
        """Outputs of the active run for rows of Phi (n, n_features) -> (n,)."""
        torch = _torch()["torch"]
        X = torch.from_numpy(self._normalize(np.atleast_2d(Phi))).to(self.device)
        z = self._forward_all(X)[self.active].cpu().numpy().astype(float)
        return z * self.y_scale + self.y_shift

    def predict_one(self, phi) -> float:
        """Output of the active run for one regressor vector (simulation
        step), on a single-run CPU copy."""
        torch = _torch()["torch"]
        net = self._cpu.get(self.active)
        if net is None:
            net = self._single(self.active).to("cpu").eval()
            self._cpu[self.active] = net
        x = torch.from_numpy(self._normalize(np.asarray(phi, dtype=float)[None, :]))
        with torch.inference_mode():
            z = float(net(x[None])[0, 0])
        return z * self.y_scale + self.y_shift

    def _single(self, r: int):
        """Single-run network holding the weights of run r."""
        T = _torch()
        net = T["Net"](1, len(self.feature_names), self.spec, self.layout)
        sd = self.net.state_dict()
        net.load_state_dict({k: (v[r:r + 1] if v.dim() and v.shape[0] == self.n_runs and k != "idx" else v).cpu()
                             for k, v in sd.items()})
        return net

    def keep(self, r: int):
        """Keep run r only (the delivered model)."""
        self.net = self._single(r).to(self.device).eval()
        self.history = {k: [v[r]] for k, v in self.history.items()}
        self.info = {**self.info, "kept_run": int(r), "n_run": self.n_runs}
        self.n_runs, self.active, self._cpu = 1, 0, {}

    # %% SAVE / LOAD

    def to_dict(self) -> dict:
        return {
            "model": self.name,
            "normalization": self.normalization,
            "feature_names": self.feature_names,
            "output": self.output,
            "specific": self.spec,
            "normalizers": self.normalizers,
            "y_shift": self.y_shift,
            "y_scale": self.y_scale,
            "shift": np.asarray(self.shift).tolist(),
            "scale": np.asarray(self.scale).tolist(),
            "history": self.history,
            "info": self.info,
        }

    def save(self, folder: Path):
        """nn.json (settings, normalisers, history) + nn.pt (weights of the
        active run: the kept run of a delivered model, or the run being
        simulated during the search)."""
        torch = _torch()["torch"]
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        d = self.to_dict()
        net = self.net
        if self.n_runs > 1:
            net = self._single(self.active)
            d["history"] = {k: [v[self.active]] for k, v in self.history.items()}
        with open(folder / "nn.json", "w") as f:
            json.dump(d, f, indent=1)
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, folder / "nn.pt")

    @classmethod
    def load(cls, folder: Path) -> "NN":
        torch = _torch()["torch"]
        folder = Path(folder)
        with open(folder / "nn.json") as f:
            d = json.load(f)
        spec = {**d["specific"], "n_run": 1}
        obj = cls(d["normalization"], d["feature_names"], d["output"], **spec)
        obj.normalizers = d["normalizers"]
        obj.y_shift, obj.y_scale = d["y_shift"], d["y_scale"]
        obj.shift, obj.scale = np.array(d["shift"]), np.array(d["scale"])
        obj.history, obj.info = d.get("history", {}), d.get("info", {})
        obj.net = _torch()["Net"](1, len(obj.feature_names), obj.spec, obj.layout)
        obj.net.load_state_dict(torch.load(folder / "nn.pt", map_location="cpu", weights_only=True))
        obj.net.eval()
        return obj
