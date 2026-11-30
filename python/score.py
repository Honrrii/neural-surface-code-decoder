"""Verify exported model parity and compare both decoders on exactly the same shots."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def result(errors, n):
    # Two-sided 95% Wilson interval for a binomial proportion.
    z = 1.95996398454
    p = errors / n
    den = 1 + z*z/n
    mid = (p + z*z/(2*n)) / den
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return dict(errors=errors, ler=p, ci95=[max(0, mid-half), min(1, mid+half)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    baseline = json.loads((run / "baseline.json").read_text())
    native = np.atleast_1d(np.genfromtxt(run / "native.csv", delimiter=",", names=True))
    ref = np.load(run / "reference.npy")
    with np.load(run / "evaluation.npz") as data:
        labels, mwpm = data["labels"], data["mwpm"]
    n = baseline["shots"]
    if any(x.shape != (n,) for x in (native, labels, mwpm, ref)):
        raise SystemExit("Shot counts disagree")
    logits = native["logit"]
    decisions = logits >= 0
    if not np.isfinite(logits).all() or not np.allclose(logits, ref, rtol=1e-4, atol=1e-5):
        raise SystemExit("Native logits disagree with the PyTorch reference")
    if np.any(decisions != (ref >= 0)):
        raise SystemExit("Native decisions disagree with PyTorch at the decision threshold")
    neural_bad = decisions != labels
    mwpm_bad = mwpm != labels
    report = dict(shots=n, max_logit_delta=float(np.max(np.abs(logits-ref))),
                  decision_mismatches=0, neural=result(int(neural_bad.sum()), n),
                  mwpm=result(int(mwpm_bad.sum()), n), always_zero=result(int(labels.sum()), n),
                  only_neural_wrong=int(np.sum(neural_bad & ~mwpm_bad)),
                  only_mwpm_wrong=int(np.sum(mwpm_bad & ~neural_bad)),
                  native_full_shot_ns={f"p{q}": int(np.percentile(native["decode_ns"], q, method="higher"))
                                       for q in (50, 95, 99)})
    (run / "score.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
