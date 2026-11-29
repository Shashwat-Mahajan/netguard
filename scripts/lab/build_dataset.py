"""
scripts/lab/build_dataset.py
Turns one lab pcap into labelled feature rows (39 ML features, unscaled).

  python scripts/lab/build_dataset.py data/lab/scan.pcap --label Probe
  python scripts/lab/build_dataset.py data/lab/benign1.pcap --label Benign

Labelling rule (by session, not by flow):
  attack labels: keep only flows between attacker and victim, give them the label
  Benign:        keep every flow with the victim and the attacker or the host
Everything else (DNS, broadcast noise) is dropped as ambiguous.
Output: data/lab/dataset/<session>.npz with X, y and the session name.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from capture.pipeline import replay_pcap  # noqa: E402
from processor.feature_schema import FlowFeatures  # noqa: E402

OUT = ROOT / "data" / "lab" / "dataset"
CLASSES = {"Benign": 0, "DoS": 1, "Probe": 2, "R2L": 3}


class Collector:
    def __init__(self, label: int, attacker: str, victim: str, host: str) -> None:
        self.label = label
        self.attacker, self.victim, self.host = attacker, victim, host
        self.rows: list[np.ndarray] = []
        self.seen = 0

    def keep(self, flow) -> bool:
        ends = {flow.src_ip, flow.dst_ip}
        if self.label == 0:
            return self.victim in ends and bool(ends & {self.attacker, self.host})
        return ends == {self.attacker, self.victim}

    def handle_flow(self, flow) -> None:
        self.seen += 1
        if self.keep(flow):
            self.rows.append(flow.to_vector())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pcap")
    ap.add_argument("--label", required=True, choices=list(CLASSES))
    ap.add_argument("--session", default="")
    ap.add_argument("--attacker", default="192.168.29.131")
    ap.add_argument("--victim", default="192.168.29.129")
    ap.add_argument("--host", default="192.168.29.1")
    a = ap.parse_args()

    pcap = Path(a.pcap)
    if not pcap.is_file():
        print(f"{pcap} not found")
        return 1
    session = a.session or pcap.stem
    c = Collector(CLASSES[a.label], a.attacker, a.victim, a.host)
    replay_pcap(pcap, c)
    if not c.rows:
        print("no flows matched the labelling rule")
        return 1
    X = np.vstack(c.rows).astype(np.float32)
    y = np.full(len(X), CLASSES[a.label], dtype=np.int32)
    assert X.shape[1] == len(FlowFeatures.ML_FEATURES)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{session}.npz"
    np.savez_compressed(out, X=X, y=y, session=session)
    print(f"{session}: kept {len(X)} of {c.seen} flows as {a.label} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
