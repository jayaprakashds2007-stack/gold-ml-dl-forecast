"""Evaluate cached walk-forward predictions, build the latest forecast and
write results/*.csv plus REPORT.md.

    python -m gold_engine.run_eval            # forecast from the snapshot's final refit
    python -m gold_engine.run_eval --live     # forecast from the fresh pull in data_live/ + cache_live/
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from . import config as C
from . import data, features
from . import evaluate as E
from . import walkforward as W
from .report import write_report


def target_crosscheck(D):
    """15m target vs next M15 close where the next bar is contiguous: must match."""
    k = C.HORIZON_NAMES.index("15m")
    t = D.t.astype("datetime64[m]")
    contiguous = (t[1:] - t[:-1]) == np.timedelta64(15, "m")
    y_next = np.log(D.S0[1:] / D.S0[:-1])
    y = D.Y[:-1, k]
    ok = contiguous & np.isfinite(y)
    return float(np.mean(np.abs(y[ok] - y_next[ok]) < 1e-9)), int(ok.sum())


def main():
    bars, meta = data.build_dataset(refresh=False)
    D = W.make_dataset(bars)
    folds = W.make_folds(D)
    checks = {"causality_max_abs_diff": features.causality_check(bars)}
    checks["target_15m_match_frac"], checks["target_15m_checked"] = target_crosscheck(D)
    checks.update(D.info)
    print("[eval] checks", checks, flush=True)

    all_rows, losses, cal_rows, weights, fit_rows = [], {}, [], [], []
    final = None
    for f in folds:
        res = E.evaluate_fold(D, f)
        print(f"[eval] {f.name} evaluated", flush=True)
        all_rows += res["rows"]
        losses.update(res["losses"])
        cal_rows += res["cal_rows"]
        for sname, st in res["stacks"].items():
            weights += [dict(r, fold=f.name, stack=sname, horizon=C.HORIZON_NAMES[r.pop("h")]) for r in st.weights_table()]
        for n, ex in res["extras"].items():
            fit_rows.append({"fold": f.name, "model": n, "fit_seconds": ex["fit_seconds"],
                             "epochs": None if ex["history"] is None else len(ex["history"]),
                             "garch_params": json.dumps(ex["params"]) if ex["params"] else None})
        if f.name == "final":
            final = res

    fc_snapshot = E.forecast_rows(D, folds[-1], final["members"])
    live_meta = None
    if "--live" in sys.argv:
        C.DATA_DIR, C.CACHE_DIR = C.ROOT / "data_live", C.ROOT / "cache_live"
        bars_l, meta_l = data.build_dataset(refresh=False)
        D_l = W.make_dataset(bars_l)
        f_l = W.make_folds(D_l)[-1]
        res_l = E.evaluate_fold(D_l, f_l)
        for sname, st in res_l["stacks"].items():
            weights += [dict(r, fold="final_live", stack=sname, horizon=C.HORIZON_NAMES[r.pop("h")]) for r in st.weights_table()]
        for n, ex in res_l["extras"].items():
            fit_rows.append({"fold": "final_live", "model": n, "fit_seconds": ex["fit_seconds"],
                             "epochs": None if ex["history"] is None else len(ex["history"]), "garch_params": None})
        fc = E.forecast_rows(D_l, f_l, res_l["members"])
        live_meta = {"pulled_at_utc": meta_l["pulled_at_utc"], "last_close_utc": meta_l["cleaning"]["M15"]["last_close_utc"],
                     "samples": len(D_l.t), "train": W.fold_table(D_l, [f_l])}
        print("[eval] live forecast from", live_meta["last_close_utc"], flush=True)
    else:
        fc = fc_snapshot

    df = pd.DataFrame(all_rows)
    wf = df[df["fold"] != "final"]
    summ = E.summarise(wf)
    oos_folds = [f.name for f in folds if f.name != "final"]
    dm = E.dm_table(losses, list(final["members"].keys()), oos_folds)
    of = E.overfit_table(summ)

    out = C.RESULTS_DIR
    df.to_csv(out / "metrics_by_fold.csv", index=False)
    summ.to_csv(out / "metrics_summary_foldmean.csv", index=False)
    dm.to_csv(out / "diebold_mariano.csv", index=False)
    of.to_csv(out / "overfitting_report.csv", index=False)
    fc.to_csv(out / "forecast_latest_all_models.csv", index=False)
    fc_snapshot.to_csv(out / "forecast_snapshot_all_models.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(out / "calibration_params.csv", index=False)
    pd.DataFrame(weights).to_csv(out / "stack_weights.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(out / "fit_times.csv", index=False)
    main_fc = fc[fc["model"] == E.MAIN].drop(columns=["family"])
    (out / "forecast_latest.json").write_text(main_fc.to_json(orient="records", indent=2))
    write_report(meta, checks, W.fold_table(D, folds), summ, df, dm, of, fc, pd.DataFrame(weights),
                 pd.DataFrame(fit_rows), len(D.t), D.X.shape[1], live_meta)
    print("[eval] wrote", out / "REPORT.md", flush=True)


if __name__ == "__main__":
    main()
