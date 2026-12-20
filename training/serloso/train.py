"""Training / evaluation for one LOSO fold."""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import DEFAULT_BATCH, DEFAULT_DIM, DEFAULT_DROPOUT, DEFAULT_EPOCHS, DEFAULT_HEADS, DEFAULT_LR, DEFAULT_WD, EMOTION_VA
from .data import (
    BalancedBatchSampler,
    GroupBatchSampler,
    FeatureStore,
    make_batch,
    mixstyle_tokens,
    sequential_batches,
    warp_tokens,
    spec_augment,
    prosody_norm_params,
    stats_norm_params,
    tta_views,
)
from .losses import (
    SpeakerClassBank,
    group_ot_loss,
    affect_geometry_loss,
    counterfactual_loss,
    cross_cov_loss,
    edc_sample_loss,
    supcon_loss,
    va_similarity,
    variance_loss,
)
from .metrics import compute_metrics
from .models import CASPERSER, StatsMLP
from .utils import fmt_seconds, json_dump, set_seed

DEFAULTS = dict(
    exp="casper",
    model="casper",
    epochs=DEFAULT_EPOCHS,
    batch_size=DEFAULT_BATCH,
    lr=DEFAULT_LR,
    wd=DEFAULT_WD,
    dropout=DEFAULT_DROPOUT,
    dim=DEFAULT_DIM,
    heads=DEFAULT_HEADS,
    enc_layers=2,
    token_layers=[0, 1, 2, 3],
    cf_every=2,
    input_norm="partial",
    d_in=1280,
    features="whisper",
    n_stat_layers=None,
    dual_branch=False,
    use_stats=True,
    use_proto=True,
    use_adv=True,
    use_style=True,
    use_mixstyle=True,
    use_supcon=True,
    use_edc=True,
    use_geo=True,
    use_cf=True,
    use_tta=True,
    use_ema=True,
    use_aug=True,
    use_warp=False,
    warp_p=0.3,
    use_mixup=False,
    mixup_alpha=0.2,
    group_ot=False,
    batch_groups=10,
    w_ot=0.5,
    ot_tau=1.0,
    w_mixup=0.5,
    use_prosody=False,
    use_va=False,
    w_va=0.1,
    use_prior_adjust=True,
    select="best",
    tau_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
    label_smoothing=0.05,
    w_supcon=0.5,
    w_edc=0.5,
    w_geo=0.1,
    w_adv=0.3,
    w_style=0.2,
    w_cf=0.5,
    w_orth=0.1,
    w_var=0.05,
    margin=0.15,
    supcon_tau=0.1,
    edc_temp=0.1,
    mixstyle_p=0.5,
    mixstyle_alpha=0.2,
    adv_warmup=15,
    cf_warmup=5,
    edc_warmup=10,
    ema_decay=0.995,
    eval_batch=128,
    grad_clip=5.0,
)


def merge_cfg(cfg: dict) -> dict:
    out = dict(DEFAULTS)
    out.update({k: v for k, v in cfg.items() if v is not None})
    return out


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        d = self.decay
        for pe, pm in zip(self.ema.parameters(), model.parameters()):
            pe.data.mul_(d).add_(pm.data, alpha=1.0 - d)
        for be, bm in zip(self.ema.buffers(), model.buffers()):
            if be.dtype.is_floating_point:
                be.data.mul_(d).add_(bm.data, alpha=1.0 - d)
            else:
                be.data.copy_(bm.data)


def build_model(cfg, n_layers, n_classes, n_speakers, token_pool, prosody_dim=163):
    if cfg["model"] == "stats_mlp":
        return StatsMLP(
            n_layers,
            d_in=cfg["d_in"],
            hidden=cfg.get("stats_hidden", 256),
            num_classes=n_classes,
            dropout=cfg["dropout"],
            use_prosody=cfg["use_prosody"],
            prosody_dim=prosody_dim,
        )
    return CASPERSER(
        n_layers=n_layers,
        num_classes=n_classes,
        num_speakers=n_speakers,
        n_stat_layers=cfg.get("n_stat_layers") or n_layers,
        token_layers=cfg.get("token_layers"),
        d_in=cfg["d_in"],
        dim=cfg["dim"],
        heads=cfg["heads"],
        enc_layers=cfg["enc_layers"],
        dropout=cfg["dropout"],
        token_pool=token_pool,
        input_norm=cfg["input_norm"],
        use_stats=cfg["use_stats"],
        use_proto=cfg["use_proto"],
        use_adv=cfg["use_adv"],
        use_style=cfg["use_style"],
        use_prosody=cfg["use_prosody"],
        prosody_dim=prosody_dim,
        use_va=cfg["use_va"],
        dual_branch=cfg["dual_branch"],
        margin=cfg["margin"],
    )


@torch.no_grad()
def predict(model, store, idx, mu, sd, device, n_classes, tta=False, batch_size=128,
            pmu=None, psd=None):
    model.eval()
    probs, zs = [], []
    for sub in sequential_batches(len(idx), batch_size):
        bidx = idx[sub]
        with_tokens = hasattr(model, "backbone")
        b = make_batch(store, bidx, device, mu, sd, with_labels=True,
                       prosody_mu=pmu, prosody_sd=psd, with_tokens=with_tokens)
        if tta and with_tokens:
            views = tta_views(b["tokens"], 3)
            p = torch.zeros(b["tokens"].shape[0], n_classes, device=device)
            for v in views:
                out = model(v, b["stats"], b.get("prosody"))
                p += F.softmax(out["logits"], dim=-1)
            p /= len(views)
            out = model(b["tokens"], b["stats"], b.get("prosody"))
            z = F.normalize(out["z"], dim=-1)
        else:
            out = model(b["tokens"], b["stats"])
            p = F.softmax(out["logits"], dim=-1)
            z = F.normalize(out["z"], dim=-1)
        probs.append(p.cpu())
        zs.append(z.cpu())
    probs = torch.cat(probs).numpy()
    zs = torch.cat(zs).numpy()
    y = store.labels[idx]
    return probs, zs, y


def adjust_probs(probs, prior, tau):
    if tau <= 0:
        return probs
    p = probs / (np.power(prior, tau)[None, :] + 1e-12)
    return p / p.sum(axis=1, keepdims=True)


def evaluate(model, store, idx, mu, sd, device, n_classes, tta, pmu=None, psd=None):
    probs, z, y = predict(model, store, idx, mu, sd, device, n_classes, tta, pmu=pmu, psd=psd)
    pred = probs.argmax(1)
    m = compute_metrics(y, pred, probs, n_classes)
    return m, probs, z


def train_fold(
    store: FeatureStore,
    fold,
    cfg: dict,
    out_dir: Path,
    seed: int,
    va_sim: torch.Tensor,
    device: torch.device,
    verbose: bool = True,
    init_state: dict | None = None,
):
    cfg = merge_cfg(cfg)
    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_classes = len(store.label_names)
    tr, va, te = fold.train_idx, fold.val_idx, fold.test_idx
    mu, sd = stats_norm_params(store, tr)
    pmu, psd = prosody_norm_params(store, tr)
    mu_t, sd_t = mu.to(device), sd.to(device)

    spk2i = {s: i for i, s in enumerate(fold.train_speakers)}
    n_spk = max(2, len(spk2i))
    y_tr = store.labels[tr]
    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float64)
    cw = np.power(1.0 / np.clip(counts, 1, None), 0.5)
    cw = cw / cw.mean()
    class_w = torch.tensor(cw, dtype=torch.float32, device=device)

    prosody_dim = store.prosody.shape[1] if store.prosody is not None else 163
    model = build_model(cfg, store.n_layers, n_classes, n_spk, store.token_pool, prosody_dim).to(device)
    init_loaded = 0
    if init_state:
        own = model.state_dict()
        filt = {k: v for k, v in init_state.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(filt, strict=False)
        init_loaded = len(filt)
    n_params = sum(p.numel() for p in model.parameters())
    ema = EMA(model, cfg["ema_decay"]) if cfg["use_ema"] else None
    bank = SpeakerClassBank(n_spk, n_classes, cfg["dim"]) if cfg["use_edc"] else None

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    warmup = max(1, int(0.05 * cfg["epochs"]))

    def lr_lambda(e):
        if e < warmup:
            return (e + 1) / warmup
        p = (e - warmup) / max(1, cfg["epochs"] - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    neutral_idx = store.label_names.index("neutral") if "neutral" in store.label_names else 0
    va_target = torch.tensor([[EMOTION_VA[c] for c in store.label_names]], dtype=torch.float32, device=device)

    best = {"uar": -1.0, "epoch": 0, "state": None}
    log_rows = []
    t0 = time.time()
    n_steps = 0

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        group_keys = None
        if cfg["group_ot"]:
            ds_name = store.uids[0].split("/")[0]
            uu = [store.uids[i] for i in tr]
            if ds_name == "CASIA":
                group_keys = np.asarray([
                    store.speakers[i] + "|" + store.uids[i].split("/")[-1] for i in tr
                ])
            elif ds_name == "BodEMODB":
                group_keys = np.asarray([u.split("/")[-1][:5] for u in uu])
        if group_keys is not None:
            sampler = GroupBatchSampler(
                group_keys, batch_groups=cfg["batch_groups"], group_size=6,
                seed=seed * 1000 + epoch,
            )
        else:
            sampler = BalancedBatchSampler(y_tr, store.speakers[tr], cfg["batch_size"], seed=seed * 1000 + epoch)
        adv_alpha = min(1.0, epoch / max(1, cfg["adv_warmup"]))
        w_adv = cfg["w_adv"] * min(1.0, epoch / max(1, cfg["adv_warmup"]))
        w_cf = cfg["w_cf"] * min(1.0, epoch / max(1, cfg["cf_warmup"]))
        w_edc = cfg["w_edc"] * min(1.0, max(0.0, (epoch - cfg["edc_warmup"]) / 10.0))
        step = 0
        sums = {}
        for local_idx in sampler:
            idx = tr[local_idx]
            step += 1
            n_steps += 1
            use_tokens = hasattr(model, "backbone")
            b = make_batch(store, idx, device, mu_t, sd_t, with_labels=True,
                           prosody_mu=pmu, prosody_sd=psd, with_tokens=use_tokens)
            y = b["y"]
            spk = torch.as_tensor([spk2i[s] for s in store.speakers[idx]], dtype=torch.long, device=device)

            tok = None
            tok_aug = None
            if use_tokens:
                tok_cpu = b["tokens"].cpu()
                if cfg["use_warp"]:
                    tok_cpu = warp_tokens(tok_cpu, p=cfg["warp_p"])
                if cfg["use_aug"]:
                    tok_cpu = spec_augment(tok_cpu)
                tok = tok_cpu.to(device)
                if cfg["use_mixstyle"] and cfg["use_cf"]:
                    if float(torch.rand(1)) < cfg["mixstyle_p"]:
                        tok_aug = mixstyle_tokens(
                            tok_cpu, p=1.0, alpha=cfg["mixstyle_alpha"]
                        ).to(device)

            out = model(tok, b["stats"], b.get("prosody"), alpha_grl=adv_alpha)
            if cfg["use_proto"]:
                scale = model.proto_scale()
                margin_t = torch.zeros(y.shape[0], n_classes, device=device)
                margin_t.scatter_(1, y.unsqueeze(1), cfg["margin"])
                logits_ce = out["head_logits"] + scale * (out["cos"] - margin_t)
            else:
                logits_ce = out["logits"]

            loss_ce = F.cross_entropy(logits_ce, y, weight=class_w, label_smoothing=cfg["label_smoothing"])
            loss = loss_ce
            parts = {"ce": float(loss_ce.detach())}

            if cfg["group_ot"] and group_keys is not None and y.shape[0] % 6 == 0:
                l_ot = group_ot_loss(out["logits"], y, group_size=6, tau=cfg["ot_tau"])
                loss = loss + cfg["w_ot"] * l_ot
                parts["group_ot"] = float(l_ot.detach())

            if cfg["use_mixup"] and hasattr(model, "head"):
                lam = float(np.random.beta(cfg["mixup_alpha"], cfg["mixup_alpha"]))
                perm = torch.randperm(y.shape[0], device=device)
                z_mix = lam * out["z"] + (1 - lam) * out["z"][perm]
                lm = model.head(z_mix)
                if cfg["use_proto"]:
                    lm = lm + model.proto_scale() * (
                        F.normalize(z_mix, dim=-1) @ F.normalize(model.proto, dim=-1).T
                    )
                l_mix = lam * F.cross_entropy(
                    lm, y, weight=class_w, label_smoothing=cfg["label_smoothing"]
                ) + (1 - lam) * F.cross_entropy(
                    lm, y[perm], weight=class_w, label_smoothing=cfg["label_smoothing"]
                )
                loss = loss + cfg["w_mixup"] * l_mix
                parts["mixup"] = float(l_mix.detach())

            if cfg["use_supcon"] and cfg["w_supcon"] > 0:
                l = supcon_loss(out["z"], y, spk, tau=cfg["supcon_tau"])
                loss = loss + cfg["w_supcon"] * l
                parts["supcon"] = float(l.detach())

            if cfg["use_adv"] and "spk_logits" in out:
                l = F.cross_entropy(out["spk_logits"], spk)
                loss = loss + w_adv * l
                parts["adv"] = float(l.detach())

            if cfg["use_style"] and "style_logits" in out:
                l_spk = F.cross_entropy(out["style_logits"], spk)
                l_orth = cross_cov_loss(out["z"], out["style"])
                loss = loss + cfg["w_style"] * l_spk + cfg["w_orth"] * l_orth
                parts["style"] = float(l_spk.detach())
                parts["orth"] = float(l_orth.detach())

            if tok_aug is not None and (step % cfg["cf_every"] == 0):
                out_aug = model(tok_aug, b["stats"], b.get("prosody"), cf_branch=True)
                l = counterfactual_loss(out["logits"], out_aug["logits"], out["z"], out_aug["z"])
                loss = loss + w_cf * l
                parts["cf"] = float(l.detach())

            if cfg["use_edc"] and bank is not None and w_edc > 0 and step % 2 == 0:
                l = edc_sample_loss(out["z"], y, spk, bank, neutral_idx, temp=cfg["edc_temp"])
                if l is not None:
                    loss = loss + w_edc * l
                    parts["edc"] = float(l.detach())
            if bank is not None and epoch > cfg["edc_warmup"]:
                bank.update(out["z"], spk, y)

            if cfg["use_va"] and "va" in out:
                l = F.smooth_l1_loss(out["va"], va_target.squeeze(0)[y])
                loss = loss + cfg["w_va"] * l
                parts["va"] = float(l.detach())

            if cfg["use_geo"]:
                l = affect_geometry_loss(model.proto, va_sim)
                loss = loss + cfg["w_geo"] * l
                parts["geo"] = float(l.detach())

            if cfg["w_var"] > 0:
                l = variance_loss(out["z"])
                loss = loss + cfg["w_var"] * l
                parts["var"] = float(l.detach())

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            if ema is not None and epoch >= 3:
                ema.update(model)
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v

        sched.step()
        eval_model = ema.ema if ema is not None else model
        val_m, _, _ = evaluate(eval_model, store, va, mu_t, sd_t, device, n_classes, tta=False,
                               pmu=pmu, psd=psd)
        if val_m["uar"] > best["uar"]:
            best = {
                "uar": val_m["uar"],
                "epoch": epoch,
                "state": {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()},
            }
        row = {
            "epoch": epoch,
            "val_uar": val_m["uar"],
            "val_war": val_m["war"],
            "lr": sched.get_last_lr()[0],
            **{f"loss_{k}": v / max(1, step) for k, v in sums.items()},
        }
        log_rows.append(row)
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(
                f"    ep{epoch:3d} valUAR {val_m['uar']:.4f} loss {row['loss_ce']:.3f} "
                f"best {best['uar']:.4f}@{best['epoch']} ({fmt_seconds(time.time()-t0)})",
                flush=True,
            )

    # ---- final EMA vs best-val EMA vs raw final -------------------------
    eval_model = ema.ema if ema is not None else model
    final_ema_m, final_ema_probs, final_ema_z = evaluate(
        eval_model, store, te, mu_t, sd_t, device, n_classes, tta=cfg["use_tta"], pmu=pmu, psd=psd
    )
    final_val_m, final_val_probs, final_val_z = evaluate(
        eval_model, store, va, mu_t, sd_t, device, n_classes, tta=False, pmu=pmu, psd=psd
    )
    if cfg["select"] == "final" or best["state"] is None:
        test_m, test_probs, test_z = final_ema_m, final_ema_probs, final_ema_z
        val_m, val_probs, val_z = final_val_m, final_val_probs, final_val_z
        selected = "final_ema"
    else:
        eval_model.load_state_dict(best["state"])
        test_m, test_probs, test_z = evaluate(
            eval_model, store, te, mu_t, sd_t, device, n_classes, tta=cfg["use_tta"], pmu=pmu, psd=psd
        )
        val_m, val_probs, val_z = evaluate(
            eval_model, store, va, mu_t, sd_t, device, n_classes, tta=False, pmu=pmu, psd=psd
        )
        selected = "best_ema"

    prior = (counts + 1.0) / (counts.sum() + n_classes)
    best_tau, best_val_adj = 0.0, val_m["uar"]
    if cfg["use_prior_adjust"]:
        for tau in cfg["tau_grid"]:
            pv = adjust_probs(val_probs, prior, tau)
            mv = compute_metrics(store.labels[va], pv.argmax(1), pv, n_classes)
            if mv["uar"] > best_val_adj + 1e-9:
                best_val_adj, best_tau = mv["uar"], float(tau)
    test_probs = adjust_probs(test_probs, prior, best_tau)
    test_m = compute_metrics(store.labels[te], test_probs.argmax(1), test_probs, n_classes)
    final_m, _, _ = evaluate(model, store, te, mu_t, sd_t, device, n_classes, tta=False,
                             pmu=pmu, psd=psd)

    pred = test_probs.argmax(1)
    result = {
        "dataset": store.uids[0].split("/")[0] if store.uids else "?",
        "fold": fold.fold,
        "seed": seed,
        "test_group": fold.test_group,
        "test_speakers": fold.test_speakers,
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_test": int(len(te)),
        "best_epoch": best["epoch"],
        "best_val_uar": best["uar"],
        "selected_checkpoint": selected,
        "val": val_m,
        "test": test_m,
        "test_best_ema": None if selected == "final_ema" else test_m,
        "test_final_ema": final_ema_m,
        "test_final_model": final_m,
        "prior_tau": best_tau,
        "val_uar_adjusted": best_val_adj,
        "n_params": int(n_params),
        "init_loaded": int(init_loaded),
        "seconds": time.time() - t0,
        "n_steps": n_steps,
        "cfg": cfg,
        "log": log_rows,
    }
    json_dump(result, out_dir / "result.json")
    np.savez_compressed(
        out_dir / "preds.npz",
        uids=np.asarray([store.uids[i] for i in te]),
        y_true=store.labels[te],
        y_pred=pred,
        probs=test_probs,
        z=test_z,
        speakers=store.speakers[te],
        val_uids=np.asarray([store.uids[i] for i in va]),
        val_y_true=store.labels[va],
        val_z=val_z,
        val_probs=val_probs,
    )
    return result
