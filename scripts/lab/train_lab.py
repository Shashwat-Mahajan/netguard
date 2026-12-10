"""
scripts/lab/train_lab.py
Trains XGBoost on a CICIDS subset plus lab sessions, then tests on lab
sessions that were NOT used for training. Compares with the current model.
Does not touch the production model files.

  python scripts/lab/train_lab.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config.settings import settings  # noqa: E402
from models.xgboost_classifier import (  # noqa: E402
    DEFAULT_PARAMS,
    IntrusionClassifier,
)
from processor.feature_schema import FlowFeatures  # noqa: E402

DATA = ROOT / "data" / "lab" / "dataset"
OUT = ROOT / "data" / "research" / "lab_model"
TRAIN = ["benign1", "scan", "flood"]
TEST = ["benign2", "benign3", "connect", "flood8080"]
NAMES = [FlowFeatures.LABEL_NAMES[i] for i in range(5)]


def load_sessions(names, scaler):
    out = {}
    for n in names:
        p = DATA / f"{n}.npz"
        if not p.is_file():
            print(f"missing session {n}: skipped")
            continue
        d = np.load(p)
        X = np.nan_to_num(d["X"], nan=0.0, posinf=0.0, neginf=0.0)
        out[n] = (scaler.transform(X).astype(np.float32), d["y"])
    return out


def cicids_subset(cap: int):
    d = settings.data_processed_dir
    X = np.load(d / "X_train_cicids.npy", mmap_mode="r")
    y = np.load(d / "y_train_cicids.npy")
    rng = np.random.default_rng(42)
    idx = []
    for c in range(5):
        ci = np.where(y == c)[0]
        if len(ci) > cap:
            ci = rng.choice(ci, cap, replace=False)
        idx.append(ci)
    idx = np.sort(np.concatenate(idx))
    return np.asarray(X[idx]), y[idx]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=60000, help="max CICIDS rows per class")
    ap.add_argument("--lab-weight", type=float, default=5.0)
    ap.add_argument("--trees", type=int, default=300)
    a = ap.parse_args()

    d = settings.data_processed_dir
    obj = joblib.load(d / "scaler.joblib")
    scaler = obj["scaler"]
    if list(obj["feature_cols"]) != list(FlowFeatures.ML_FEATURES):
        print("WARNING: scaler feature order differs from ML_FEATURES")

    train = load_sessions(TRAIN, scaler)
    test = load_sessions(TEST, scaler)
    if not train:
        print("no training sessions found")
        return 1

    Xc, yc = cicids_subset(a.cap)
    Xl = np.vstack([v[0] for v in train.values()])
    yl = np.concatenate([v[1] for v in train.values()])
    X = np.vstack([Xc, Xl])
    y = np.concatenate([yc, yl]).astype(np.int32)
    w = IntrusionClassifier._compute_sample_weights(y)
    w[len(yc) :] *= a.lab_weight
    print(
        f"training rows: {len(yc):,} CICIDS + {len(yl):,} lab " f"({', '.join(train)})"
    )

    params = {k: v for k, v in DEFAULT_PARAMS.items() if k != "early_stopping_rounds"}
    params.update(n_estimators=a.trees, n_jobs=4)
    lab = XGBClassifier(**params)
    lab.fit(X, y, sample_weight=w)
    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(lab, OUT / "xgboost_lab.joblib")

    central = joblib.load(d / "xgboost_model.joblib")
    rows = {}
    print(
        f"\n{'held-out session':<18}{'flows':>7}{'expected':>10}"
        f"{'central ok':>12}{'lab-trained ok':>16}"
    )
    for n, (Xs, ys) in test.items():
        exp = int(ys[0])
        res = {}
        for name, m in (("central", central), ("lab", lab)):
            pred = m.predict(Xs)
            res[name] = float(np.mean(pred == exp))
            res[name + "_pred"] = np.bincount(pred, minlength=5).tolist()
        rows[n] = {"flows": len(ys), "expected": NAMES[exp], **res}
        print(
            f"{n:<18}{len(ys):>7}{NAMES[exp]:>10}"
            f"{res['central']:>11.1%}{res['lab']:>15.1%}"
        )

    print("\nprediction counts [Benign, DoS, Probe, R2L, U2R]")
    for n, r in rows.items():
        print(f"{n:<18} central {r['central_pred']}   lab {r['lab_pred']}")

    Xt = np.load(d / "X_test_cicids.npy")
    yt = np.load(d / "y_test_cicids.npy")
    f_c = f1_score(yt, central.predict(Xt), average="macro", zero_division=0)
    f_l = f1_score(yt, lab.predict(Xt), average="macro", zero_division=0)
    print(f"\nCICIDS test macro-F1: central {f_c:.4f}   lab-trained {f_l:.4f}")

    out = OUT / "results.json"
    out.write_text(
        json.dumps(
            {
                "sessions": rows,
                "cicids_f1": {"central": f_c, "lab": f_l},
                "train_sessions": list(train),
                "lab_weight": a.lab_weight,
            },
            indent=2,
        )
    )
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
