"""Train on fresh simulated shots, export batch-one ONNX, and save reference logits."""
import argparse
import json
from pathlib import Path

import numpy as np
import stim
import torch
from torch import nn


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--seed", type=int, default=17)
    a = p.parse_args()
    metadata = json.loads((a.run / "baseline.json").read_text())
    if a.steps < 1 or a.batch < 1 or not 0 <= a.seed < 2**63 or a.seed == metadata["eval_seed"]:
        p.error("use positive steps/batch and a distinct 63-bit training seed")
    circuit = stim.Circuit.from_file(a.run / "memory.stim")
    width = circuit.num_detectors
    sampler = circuit.compile_detector_sampler(seed=a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    model = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(a.steps):
        detectors, flips = sampler.sample(a.batch, separate_observables=True)
        logits = model(torch.from_numpy(detectors).float())
        loss = loss_fn(logits, torch.from_numpy(flips).float())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    packed = np.fromfile(a.run / "detectors.bin", dtype=np.uint8).reshape(metadata["shots"], -1)
    with torch.inference_mode():
        references = []
        for start in range(0, len(packed), 4096):
            bits = np.unpackbits(packed[start:start+4096], axis=1, count=width, bitorder="little")
            references.append(model(torch.from_numpy(bits).float()).flatten().numpy())
        np.save(a.run / "reference.npy", np.concatenate(references))
        torch.onnx.export(model, (torch.zeros(1, width),), str(a.run / "decoder.onnx"),
                          input_names=["detectors"], output_names=["logit"],
                          opset_version=18, dynamo=True, external_data=False)
    info = dict(steps=a.steps, batch=a.batch, train_shots=a.steps * a.batch, seed=a.seed,
                width=width, hidden=32, torch=torch.__version__)
    (a.run / "training.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
