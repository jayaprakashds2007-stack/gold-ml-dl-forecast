"""Train every model on every walk-forward fold (cached; safe to re-run).

    python -m gold_engine.run_train all|ml|dl [--refresh]
"""
import sys
import time
import warnings

warnings.filterwarnings("ignore")

from . import config as C
from . import data
from . import walkforward as W


def main():
    group = sys.argv[1] if len(sys.argv) > 1 else "all"
    refresh = "--refresh" in sys.argv
    names = {"all": W.ALL_MODELS, "ml": W.BENCH_MODELS + W.ML_MODELS, "dl": W.DL_MODELS}[group]
    only_folds = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--folds=")), None)
    if "--reverse" in sys.argv:          # lets a second process work from the other end of the queue
        names = names[::-1]
    log_path = C.RESULTS_DIR / f"train_log_{group}{C._SUFFIX}.txt"

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a") as fh:
            fh.write(msg + "\n")

    t0 = time.time()
    bars, meta = data.build_dataset(refresh=refresh)
    D = W.make_dataset(bars)
    folds = W.make_folds(D)
    W.fold_table(D, folds).to_csv(C.RESULTS_DIR / f"fold_definitions{C._SUFFIX}.csv", index=False)
    if only_folds:
        folds = [f for f in folds if f.name in only_folds]
    log(f"[train] group={group} threads={C.N_THREADS} samples={len(D.t)} features={D.X.shape[1]} "
        f"data_last_close={meta['cleaning']['M15']['last_close_utc']}")
    W.train_all(D, folds, names, log)
    log(f"[train] group={group} done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
