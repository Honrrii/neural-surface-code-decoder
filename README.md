# Neural surface-code decoder lab

Generate a simulated quantum memory experiment, predict one logical bit with a small neural network, then run the learned weights on a CPU from C++20. The reference implementation gives you a working system to study and a baseline for your own changes. Start with one of the two paths below. The six-month project plan and independent exercises are in [ROADMAP.md](ROADMAP.md).

## First 30 minutes on Windows

Use 64-bit Python 3.12. Open PowerShell in the extracted folder containing this README. The first exercise requires only Python and the packages in requirements.txt. The explicit interpreter path also works when PowerShell script activation is disabled.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe python/baseline.py --out runs/clean --distance 3 --noise 0 --shots 256
.\.venv\Scripts\python.exe python/baseline.py --out runs/d3 --distance 3 --noise 0.005 --shots 10000
```

**Pass condition.** The clean run has 24 detectors, zero logical flips and zero matching errors. In the noisy run, compare `always_zero_errors` with `mwpm_errors`. Divide each by `shots`. Exact noisy counts can vary with Stim version, CPU instructions and sampling configuration. Choose a fresh output folder for each new baseline.

**Your first explanation.** A shot is one complete simulated memory experiment. A detector bit records whether a specified measurement parity differed from the expected noiseless parity. The label records whether the final logical X observable flipped. Many physical fault patterns have the same logical effect. The decoder succeeds whenever its predicted flip agrees with the label. Labels stay out of the decoder inputs.

## Run the neural and native path on Windows

Use a Windows x64 machine with CMake 3.20+ and the Visual Studio 2022 C++ desktop build tools. Start from the same project directory and virtual environment. The SDK helper verifies the pinned Microsoft NuGet package and extracts the native CPU runtime locally.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe python/train.py runs/d3
.\.venv\Scripts\python.exe tools/get_runtime.py
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
.\build\Release\qec_decode.exe runs/d3
.\.venv\Scripts\python.exe python/score.py runs/d3
.\.venv\Scripts\python.exe python/compare_calls.py runs/d3
```

To replay the supplied model before training, copy `examples/d3` to a fresh folder under `runs`, pass that folder to the C++ executable and run `score.py`. The scoring step needs only NumPy. Training and exporting a fresh model additionally require the packages in requirements-train.txt.

## Run on Linux x86-64

Use Python 3.12, a C++20 compiler, make and CMake 3.20+. These commands assume Bash.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-train.txt
python python/baseline.py --out runs/d3
python python/train.py runs/d3
python tools/get_runtime.py
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/qec_decode runs/d3
python python/score.py runs/d3
python python/compare_calls.py runs/d3
```

## Follow one shot through the program

| Stage | What to inspect |
|---|---|
| Generate | `python/baseline.py` saves the actual Stim circuit, little-endian packed detector bytes, held-out labels, matching predictions and baseline statistics. Each shot occupies ceil(detectors / 8) bytes. |
| Learn | `python/train.py` streams fresh shots from a separate seed. A 32-unit ReLU hidden layer produces one logit. The decision is flip when the logit is at least zero. The default training budget is 512 batches × 512 shots. Use `--steps 2048` for 1,048,576 shots without storing the training set. |
| Export | PyTorch exports a fixed batch-one ONNX model and saves reference logits for held-out inputs. Reference files are for validation only. |
| Decode | `cpp/decode.cpp` reads the packed input, expands bits least-significant first, and runs ONNX Runtime with reusable input/output buffers and a single intra-op thread. File I/O, session creation, and 256 warm-up calls occur outside the timed loop. Internal allocator activity is unmeasured. |
| Compare | `python/score.py` checks numerical agreement and every decision, then reports per-shot logical error rates, Wilson 95% intervals, paired disagreement counts and C++ p50/p95/p99 latency. |
| Time both APIs | `python/compare_calls.py` starts each Python call at a packed shot and ends at a decision. It alternates call order and records raw samples and percentiles. Neural timing includes dense feature conversion. Matching accepts packed input directly. |

Set `--distance 5` or `--distance 7` in the baseline command, use a fresh run directory and repeat training, native decoding and scoring. The model input width is fixed by the circuit. The default memory experiment uses d rounds at distance d. The shared noise parameter controls four specified simulated channels, recorded in memory.stim. It is a synthetic circuit-level model.

## Read the numbers

* **Accuracy.** LER here is failed logical predictions divided by complete memory shots. The always-zero predictor shows how often simply predicting “no flip” works. Use the two “only wrong” counts to study shots where one decoder succeeds and the other fails.
* **Native latency.** The C++ clock spans unpacking plus one ONNX call for an entire shot. The experiment excludes scheduling a stream, data transmission, acquisition of earlier rounds and return of feedback to hardware. Re-run several times on an idle machine. Report the CPU, compiler, flags, run size, warm-up, thread settings and variation across runs.
* **Fair speed comparison.** Compare the two p99 values in python_calls.json for Python-to-Python calls. baseline.json separately reports batch throughput. A claim about native algorithm speed requires matching native timers, a common input/output boundary and repeated trials. A hardware feedback claim needs measurement of the whole feedback path.
* **Independent evaluation.** The supplied seed and example sets are development references. For tuning, use a separate validation seed. Freeze architecture, threshold and noise conditions before generating a fresh final test set. Add independent seeds and collect enough failures for meaningful intervals, especially at low noise.
* **Reproducibility.** The archive includes all three reference runs in examples/ and the raw timing samples. To record the complete environment on your machine, save `python -m pip freeze`, the build type, CPU model and operating system alongside a run. Keep benchmark output separate from source edits.

## Primary references

- [Stim getting-started notebook](https://github.com/quantumlib/Stim/blob/main/doc/getting_started.ipynb)
- [PyMatching surface-code tutorial and API](https://pymatching.readthedocs.io/en/latest/)
- [PyTorch ONNX export](https://docs.pytorch.org/docs/stable/onnx.html)
- [ONNX Runtime C++ distribution](https://onnxruntime.ai/docs/get-started/with-cpp.html)
- [Experimental measurements distinguishing throughput and feedback latency](https://doi.org/10.1038/s41467-026-73331-6)

## Reference run from the starter

The following numbers come from the included examples. Each model saw 262,144 training shots and 10,000 held-out shots, with noise probability 0.005 and rounds equal to distance. The host reported an Intel Xeon Platinum 8573C on Linux x86-64. The runner used GCC 14.2, CMake Release and CPU ONNX Runtime 1.22.0. Timing captures one warm run per distance on a shared host. All 30,000 native decisions matched PyTorch.

| Distance | Detectors | Always-zero LER | Neural LER | PyMatching LER | Native unpack + inference p99 |
|---|---:|---:|---:|---:|---:|
| 3 | 24 | 10.27% | 3.60% | 1.70% | 1.486 µs |
| 5 | 120 | 23.68% | 17.67% | 1.68% | 2.718 µs |
| 7 | 336 | 34.59% | 34.62% | 1.29% | 4.224 µs |

At distance 7 the small model made three more mistakes than always predicting zero. To investigate, inspect logits and disagreement counts on development shots, then change either training budget or model structure in a controlled experiment. The sample establishes a baseline you can beat or explain.
