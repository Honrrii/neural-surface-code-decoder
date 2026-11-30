"""Measure one complete packed shot per Python API call for each decoder."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort
import pymatching
import stim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    circuit = stim.Circuit.from_file(run / "memory.stim")
    n = json.loads((run / "baseline.json").read_text())["shots"]
    width = circuit.num_detectors
    packed = np.fromfile(run / "detectors.bin", dtype=np.uint8).reshape(n, (width+7)//8)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(run / "decoder.onnx"), sess_options=opts,
                                   providers=["CPUExecutionProvider"])
    graph = pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True))

    def neural(row):
        dense = np.unpackbits(row, axis=1, count=width, bitorder="little").astype(np.float32)
        return session.run(["logit"], {"detectors": dense})[0][0, 0] >= 0

    def matching(row):
        return graph.decode_batch(row, bit_packed_shots=True)[0, 0]

    with np.load(run / "evaluation.npz") as data:
        mwpm = data["mwpm"]
    expected = [np.load(run / "reference.npy") >= 0, mwpm]
    functions = [neural, matching]
    times = np.empty((2, n), dtype=np.int64)
    for i in range(256):
        row = packed[i % n:(i % n)+1]
        for decode in functions:
            decode(row)
    for i in range(n):
        row = packed[i:i+1]
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            start = perf_counter_ns()
            decision = functions[j](row)
            times[j, i] = perf_counter_ns() - start
            if decision != expected[j][i]:
                raise RuntimeError(f"Replay mismatch at shot {i} for decoder {j}")
    np.save(run / "python_call_ns.npy", times)
    summary = {name: {f"p{q}": int(np.percentile(values, q, method="higher")) for q in (50, 95, 99)}
               for name, values in zip(["onnx_python_ns", "pymatching_python_ns"], times)}
    summary.update(shots=n, warmup_per_decoder=256, python=platform.python_version(),
                   ort=ort.__version__, pymatching=pymatching.__version__)
    (run / "python_calls.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
