"""Phase 2 fine-tuning of HCMAN inside the MCP workbench.

    python -m hcman.train --config config/study.yaml --study-dir /workbench/hcman_study \
        --out /workbench/hcman_run1 \
        --init-weights /workbench/hcman_pretrain/encoders.pt \
        --preprocessors /workbench/hcman_pretrain/preprocessors.pkl [--size small]

First-time training: run hcman.pretrain first (from scratch, inside MCP) and pass both of its
outputs here. Without --init-weights every encoder starts from random weights.

Optimizer and schedule follow the Model Details Form: AdamW with lr 1e-4 (encoders) /
3e-4 (fusion) / 5e-4 (heads), weight decay 0.01, 500-step warmup + cosine, batch 32, mixed
precision on GPU, gradient clipping 1.0, early stopping with patience 15. Early stopping uses
validation macro-AUROC over the six conditions instead of accuracy: with prevalences of 2–17%,
accuracy rewards predicting "no condition".
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from mcp_adapter.concepts import CONDITION_ORDER
from mcp_adapter.config import StudyConfig
from mcp_adapter.privacy import write_report

from .data import COND_Y, StudyData, collate
from .elm import MultiLayerELM
from .evaluate import TARGETS, evaluate, fairness_table, operating_threshold, predict
from .losses import LossWeights, hcman_loss
from .model import HCMAN, HCMANConfig

log = logging.getLogger("hcman.train")


def balanced_sampler(rows, held_back=()) -> WeightedRandomSampler:
    """Up-weight women with rare conditions (inverse prevalence), the form's class-imbalance aim
    without SMOTE (which cannot synthesize a matching ECG / echo / EHR history). Held-back
    conditions do not drive the weights."""
    Y = rows[[f"y_{c}" for c in CONDITION_ORDER if c not in held_back]].to_numpy()
    prev = Y.mean(0).clip(1e-3)
    w = 1.0 + (Y / prev).max(1) / (1 / prev).mean()
    return WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(w), replacement=True)


def macro_auroc(df, held_back=()) -> float:
    s = [roc_auc_score(df[f"y_{c}"], df[f"p_{c}"]) for c in CONDITION_ORDER
         if c not in held_back and df[f"y_{c}"].nunique() == 2]
    return float(np.mean(s)) if s else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--study-dir", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--init-weights")
    ap.add_argument("--preprocessors", help="preprocessors.pkl from hcman.pretrain (required with --init-weights)")
    ap.add_argument("--size", choices=["full", "small"]); ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=32); ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--grad-accum", type=int, default=1,
                    help="accumulate gradients over N batches; e.g. --batch-size 8 --grad-accum 4 keeps the "
                         "form's effective batch of 32 on a 40 GB A100")
    ap.add_argument("--warmup", type=int, default=500); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-imaging", action="store_true", help="skip ECG/echo loading (EHR-only ablation)")
    ap.add_argument("--no-echo", action="store_true",
                    help="use ECG but skip echo (before echo access is granted); echo is treated as missing")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run in the same --out folder from its last finished epoch")
    ap.add_argument("--report-dir", help="where reports 10-12 go (default: privacy.report_dir); "
                                         "use one folder per run so runs do not overwrite each other")
    ap.add_argument("--site-adv-weight", type=float, default=0.1,
                    help="lambda_site_adv; 0 turns the site adversary off (fewer than 2 usable sites)")
    ap.add_argument("--fair-weight", type=float, default=0.3, help="lambda_fair (form: 0.3)")
    ap.add_argument("--fair-mace-weight", type=float, default=1.0,
                    help="weight on Black women's MACE loss; e.g. 3 to target the MACE AUROC gap (1 = off)")
    ap.add_argument("--score-only", action="store_true",
                    help="no training: load hcman_best.pt from --out, score val and test, write the reports")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = StudyConfig.load(a.config)
    if a.report_dir:
        cfg.report_dir = a.report_dir
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)

    if a.init_weights and not a.preprocessors:
        ap.error("--init-weights needs --preprocessors from the same pre-training run (lab encoding must match)")
    pre = None
    if a.preprocessors:
        from .data import Preprocessors
        pre = Preprocessors.load(a.preprocessors)
        co = pd.read_pickle(Path(a.study_dir) / "cohort.pkl")
        pre.sites = sorted(co.loc[co.split == "train", "site"].astype(str).unique())
    data = StudyData(a.study_dir, cfg, pre)
    size = a.size or cfg.model_size
    mk = HCMANConfig.small if size == "small" else HCMANConfig
    mc = mk(n_sites=max(len(data.pre.sites), 1),
            condition_head=cfg.condition_head)
    elm = MultiLayerELM(mc.repro_in, mc.elm_hidden, seed=cfg.seed).fit(data.repro_matrix("train"))
    model = HCMAN(mc, elm).to(dev)
    if a.init_weights:      # encoders pre-trained from scratch inside MCP by hcman.pretrain
        enc = torch.load(a.init_weights, map_location=dev)
        missing, unexpected = model.load_state_dict(enc, strict=False)
        if unexpected:
            raise ValueError(f"init weights do not match this model size: {unexpected[:5]}")
        log.info("loaded %d pre-trained tensors (%s)", len(enc), sorted({k.split('.')[0] for k in enc}))
    else:
        log.warning("no --init-weights: all encoders start from random initialization")
    n_params = sum(p.numel() for p in model.parameters())
    log.info("HCMAN %s: %.1fM parameters", size, n_params / 1e6)
    log.info("EHR model: %s on %d diagnosis / drug-class features", data.pre.ehr.kind, len(data.pre.ehr.features))

    held = tuple(cfg.held_back_conditions)
    if held:
        log.info("conditions held back from training and targets: %s", ", ".join(held))
    T = mc.echo_frames
    modalities = ["ehr", "labs", "repro"] + ([] if a.no_imaging else ["ecg"]) + \
        ([] if a.no_imaging or a.no_echo else ["echo"])
    log.info("streams used: %s", ", ".join(modalities))
    io = dict(echo_frames=T, load_imaging=not a.no_imaging, load_echo=not a.no_echo)
    tr, va, te = (data.split(n, **io) for n in ("train", "val", "test"))
    if "ecg" in modalities:
        n_ecg = int(tr.rows.person_id.isin(data.ecg.keys()).sum())
        log.info("training women with an ECG: %d of %d", n_ecg, len(tr))
        if n_ecg == 0:
            raise SystemExit("ECG requested but no training woman has an ECG record; check ecg_records.pkl")
    kw = dict(batch_size=a.batch_size, collate_fn=collate, num_workers=a.workers)
    dl_tr = DataLoader(tr, sampler=balanced_sampler(tr.rows, held), drop_last=len(tr) > a.batch_size, **kw)
    dl_va, dl_te = DataLoader(va, **kw), DataLoader(te, **kw)

    opt = torch.optim.AdamW(model.param_groups())
    accum = max(1, a.grad_accum)
    total_steps = a.epochs * max(-(-len(dl_tr) // accum), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(s / total_steps, 1.0))))
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    w = LossWeights(site_adv=a.site_adv_weight, fair=a.fair_weight, fair_mace=a.fair_mace_weight, held_back=held)
    best, bad, step, history, start, stopped = -1.0, 0, 0, [], 0, False
    last = out / "last.pt"
    if a.resume and last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        best, bad, step, history, stopped = ck["best"], ck["bad"], ck["step"], ck["history"], ck["stopped"]
        start = ck["epoch"] + 1
        log.info("resuming after epoch %d (best val macro-AUROC %.4f)", ck["epoch"], best)

    if a.score_only:
        if not (out / "hcman_best.pt").exists():
            raise SystemExit(f"--score-only needs {out / 'hcman_best.pt'} from a finished run")
        if last.exists():
            ck = torch.load(last, map_location=dev, weights_only=False)
            best, history = ck["best"], ck["history"]
        start = a.epochs
        log.info("score only: no training; scoring the saved best model")

    for epoch in range(start, a.epochs):
        if stopped:
            break
        model.set_imaging_frozen(epoch < cfg.freeze_imaging_backbones_epochs)
        model.train(); losses = []
        opt.zero_grad(set_to_none=True)
        for i, b in enumerate(dl_tr):
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            p = step / total_steps
            lam = 2.0 / (1.0 + math.exp(-10 * p)) - 1.0          # DANN GRL schedule
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                o = model(b, grl_lambda=lam)
            loss, parts = hcman_loss({k: v.float() for k, v in o.items()}, b, w, mc.condition_head)
            scaler.scale(loss / accum).backward()
            if (i + 1) % accum == 0 or i + 1 == len(dl_tr):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step(); step += 1
                opt.zero_grad(set_to_none=True)
            losses.append(parts)
        pv = predict(model, dl_va, dev, mc.condition_head)
        score = macro_auroc(pv, held)
        mean = {k: float(np.mean([l[k] for l in losses])) for k in losses[0]} if losses else {}
        history.append({"epoch": epoch, "val_macro_auroc": score, **mean})
        log.info("epoch %d  loss %.4f  val macro-AUROC %.4f", epoch, mean.get("total", float("nan")), score)
        s = 0.0 if math.isnan(score) else score
        if s > best:
            best, bad = s, 0
            torch.save({"state_dict": model.state_dict(), "model_config": asdict(mc)}, out / "hcman_best.pt")
            data.pre.save(out / "preprocessors.pkl")
        else:
            bad += 1
            stopped = bad >= a.patience
        tmp = last.with_suffix(".tmp")      # saved every epoch so a lost GPU session costs at most one
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "bad": bad, "step": step,
                    "history": history, "stopped": stopped}, tmp)
        tmp.replace(last)
        if stopped:
            log.info("early stop at epoch %d", epoch)

    ck = torch.load(out / "hcman_best.pt", map_location=dev)
    model.load_state_dict(ck["state_dict"])
    pv, pt = predict(model, dl_va, dev, mc.condition_head), predict(model, dl_te, dev, mc.condition_head)
    # operating points chosen on validation, shipped with the model for the app
    margin = float(cfg.evaluation.get("sensitivity_margin", 0.0))
    thr = {}
    names = [c for c in CONDITION_ORDER] + ["mace", "postpartum", "atypical", "fmd_trigger"]
    for name in names:       # every task gets an operating point, not only those with a form target
        metric, target = TARGETS.get(name, ("auroc", None))
        y, p = pv.get(f"y_{name}"), pv.get(f"p_{name}")
        if y is None:
            continue
        m = pv[f"m_{name}"] > 0 if f"m_{name}" in pv else slice(None)
        thr[name] = operating_threshold(y[m].values, p[m].values, metric, target, margin)
    (out / "thresholds.json").write_text(json.dumps(thr, indent=2))
    (out / "held_back.json").write_text(json.dumps(list(held)))
    rep = Path(cfg.report_dir)
    stratum = data.cohort.set_index("person_id").stratum
    for df in (pv, pt):
        df["stratum"] = df.person_id.map(stratum)
    ev_cfg = cfg.evaluation or {}
    write_report(evaluate(pv, pt, n_boot=a.n_boot, min_cell=cfg.min_cell_size, sensitivity_margin=margin,
                          held_back=held, acute_strata=ev_cfg.get("acute_strata"),
                          baseline_margin=float(ev_cfg.get("baseline_margin", 0.02))),
                 "10_test_metrics", rep)
    write_report(fairness_table(pv, pt, cfg.min_cell_size, n_boot=a.n_boot, seed=cfg.seed), "11_fairness", rep)
    from .fairness_diagnostics import stratified_mace_fairness
    if "fair_group" in pt and "p_mace" in pt:
        write_report(stratified_mace_fairness(pt, data.cohort, cfg.min_cell_size, n_boot=min(a.n_boot, 500),
                                              seed=cfg.seed), "11b_fairness_by_slice", rep)
    # row-level predictions stay in the workspace run folder, never in the reports
    pv.to_pickle(out / "val_predictions.pkl"); pt.to_pickle(out / "test_predictions.pkl")
    write_report({"params_millions": round(n_params / 1e6, 2), "best_val_macro_auroc": best,
                  "epochs_run": len(history), "modalities": modalities,
                  "loss_weights": {"fair": a.fair_weight, "fair_mace": a.fair_mace_weight,
                                   "site_adv": a.site_adv_weight}, "history": history}, "12_training_summary", rep)
    (out / "model_config.json").write_text(json.dumps(asdict(mc), indent=2))
    return best


if __name__ == "__main__":
    main()
