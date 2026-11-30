"""Create a held-out surface-code memory experiment and its matching baseline."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pymatching
import stim


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--distance", type=int, choices=[3, 5, 7], default=3)
    p.add_argument("--noise", type=float, default=0.005)
    p.add_argument("--shots", type=int, default=10000)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.shots < 1 or not 0 <= a.noise <= 1 or not 0 <= a.seed < 2**63:
        p.error("use positive shots, probability in [0, 1], and a 63-bit unsigned seed")
    if a.out.exists():
        p.error("choose a fresh run directory so existing results stay together")
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=a.distance, rounds=a.distance,
        after_clifford_depolarization=a.noise, before_round_data_depolarization=a.noise,
        before_measure_flip_probability=a.noise, after_reset_flip_probability=a.noise,
    )
    sampler = circuit.compile_detector_sampler(seed=a.seed)
    packed, obs = sampler.sample(a.shots, separate_observables=True, bit_packed=True)
    labels = obs[:, 0] & 1
    graph = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True)
    )
    graph.decode_batch(packed[:1], bit_packed_shots=True)
    start = perf_counter_ns()
    predictions = graph.decode_batch(packed, bit_packed_shots=True)[:, 0]
    elapsed = perf_counter_ns() - start
    errors = int(np.count_nonzero(predictions != labels))
    report = dict(distance=a.distance, rounds=a.distance, noise=a.noise, shots=a.shots,
                  eval_seed=a.seed, detectors=circuit.num_detectors, mwpm_errors=errors,
                  mwpm_ler=errors / a.shots, always_zero_errors=int(labels.sum()),
                  mwpm_batch_shots_per_second=a.shots * 1e9 / elapsed,
                  stim=stim.__version__, pymatching=pymatching.__version__,
                  numpy=np.__version__, platform=platform.platform())
    a.out.mkdir(parents=True)
    circuit.to_file(a.out / "memory.stim")
    packed.tofile(a.out / "detectors.bin")
    np.savez(a.out / "evaluation.npz", labels=labels, mwpm=predictions)
    (a.out / "baseline.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
