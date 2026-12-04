# SurgLaVi (SurgCLIP-β) Inference Benchmark on AMD Strix Halo: Summary

Branch: `torch-compile` (fork `jackl-xilinx/SurgLaVi`, commit `5f7eed0` "Add inference wrapper", 2026-10-09)
Runs recorded: 2026-10-09 00:26 – 00:31

## 1. Test platform

| Result dir | Host | GPU | ROCm | PyTorch | Python venv |
|---|---|---|---|---|---|
| `219_rocm10.1.0/` | xcoradaie219 | Strix Halo iGPU (gfx1151) | 10.1.0 | 2.13.0+rocm10.1.0 | `/wrk/xcohdnobkup1/jacklo/rocm-10.1-pytorch` |

Only the 219 / ROCm 10.1.0 machine was benchmarked for SurgLaVi. There are no runs from 217 (ROCm 7.2.4) or keystone3 (R9700).

## 2. Benchmark setup

`./run.sh --all` runs:

```
python inference.py --model SurgCLIP-B --backend {eager|inductor} --data-source synthetic \
       --num-clips 200 --num-frames 16 --batch-size 4 --half --output-format csv
```

- **Model:** SurgCLIP-β (`SurgCLIP-B`), a CLIP-style video–text dual encoder.
  - Weights come from `huggingface.co/aleperez24/SurgCLIP` (`surgclip_beta.pth`) via the `surgclip` package.
  - The only load warning is the harmless unexpected key `text_encoder.embeddings.position_ids`.
- **Input:** FP16, batch size 4. Each clip is 16 random frames at 224×224, laid out `[B, T, C, H, W]`.
- **Each forward pass:** `model(clip_batch, tokens)` encodes the clip and the 7 default zero-shot text labels (cholecystectomy phases) and scores them against each other. The text encoder therefore runs on every call.
- **Timing:** 5 warm-up batches (20 clips), then 180 clips timed (45 full batches, no partial batch).
- **Compile setting:** inductor is applied with `torch.compile(..., dynamic=True)`.

## 3. Results

| Backend | Throughput (clips/s) | Frames/s (×16) | p50 latency (ms/clip) | p95 | p99 | Batch latency (ms, batch of 4) |
|---|---|---|---|---|---|---|
| eager    | 21.41 | 343 | 46.63 | 47.23 | 47.69 | ≈186.5 |
| inductor | 19.28 | 308 | 51.71 | 52.37 | 52.39 | ≈206.8 |

Inductor is **0.90× eager, i.e. about 10% slower**.

### Key takeaways

1. **SurgCLIP-β runs on Strix Halo with ROCm 10.1.0** at about 21 clips/s (16-frame clips), or about 340 frames/s, in FP16 eager mode.
2. **`torch.compile` (inductor) did not help; it was about 10% slower.** The likely cause is `dynamic=True`, which produces shape-generic kernels instead of kernels specialised to the fixed benchmark shape. Unlike SurgeNet, there is no recompile outlier here: every batch is the same size and latencies are very stable (p99 is within 1% of p50).
3. Run-to-run variance is low for both backends. Each batch stays within ±1% of its run's median.

## 4. Changes made in the local fork

### Committed on branch `torch-compile` (`5f7eed0`, new files relative to `main`)

- **`inference.py`** (new, 470 lines): a SurgCLIP inference and benchmark driver.
  - Loads the model through `surgclip.load()` and tokenizes the zero-shot labels. `--labels` overrides the defaults.
  - Backends: `eager`, `inductor`, `inductor-reduce-overhead`, `inductor-max-autotune`, all with `dynamic=True`.
  - Data sources: `synthetic`, `folder` (frames, centred window), `frame` (a single image expanded into a clip) and `stream` (a video file or camera, with a sliding 16-frame window).
  - Options: `--half`, `--batch-size`, `--num-frames`, `--warmup`.
  - Timing: synchronised per batch, with CSV or text output plus a summary (clips/s, avg, p50, p95, p99).
- **`run.sh`** (new): a sweep driver.
  - `--all` runs SurgCLIP-B with {eager, inductor}. `--model/--backend` runs a single combination.
  - Results are tagged with the last 3 characters of the hostname. Unlike SurgeNet's `run.sh`, the ROCm version is not in the file names.

### Changes outside the repo (needed to run)

- **Patched `surgclip` in the venv:** `site-packages/surgclip/bert_tokenizer.py` (original kept as `bert_tokenizer.py.bak`, edited 2026-10-08 22:25).
  - In `BertTokenizer.__init__`, the vocab-file check and `self.vocab = load_vocab(vocab_file)` were moved to *before* `super().__init__(...)`.
  - This is needed because the venv has `transformers` 4.56.1, while `requirements.txt` pins 4.30.2. Newer `PreTrainedTokenizer.__init__` reads the vocabulary during base-class initialisation, so the original order fails because `self.vocab` doesn't exist yet.
  - The repo copy at `src/surgclip/surgclip/bert_tokenizer.py` is **still unpatched**, so a fresh `pip install -e src/surgclip` would hit the same failure.
- **Environment differs from `requirements.txt`:** that file pins CUDA 12.4 / torch 2.6.0 wheels. The ROCm run used torch 2.13.0+rocm10.1.0, triton 3.8.0 (ROCm), transformers 4.56.1 and tokenizers 0.22.2.
- **NumPy/SciPy warning:** SciPy warned "NumPy >=1.23.5 and <2.5.0 is required … (detected version 2.5.3)". It did not affect the run. The venv now has numpy 2.4.6.

### Untracked / local-only

- `219_rocm10.1.0/`: results (`run_all.log`, per-run logs and CSVs).
- `prepare.sh`: SurgLaVi-β video download and frame-extraction helper. It still has the placeholder `/path/to/cookies.txt` and isn't needed for the synthetic benchmark.
- `2509.10555v2.pdf`: the SurgLaVi paper.
- `src/__pycache__/`.

## 5. Suggested follow-ups

- Re-run inductor with `dynamic=False` (the default). Also try `inductor-max-autotune` and `inductor-reduce-overhead`; these modes are implemented but haven't been run.
- Benchmark the video encoder alone, with text embeddings precomputed once. That represents deployment better, since the labels are fixed.
- Run the same sweep on 217 (ROCm 7.2.4) and keystone3 (R9700) so it can be compared with SurgeNet.
- Apply the `bert_tokenizer.py` fix to `src/surgclip/surgclip/bert_tokenizer.py` in the repo, and add a ROCm requirements file.
- Add the ROCm version to the result file names in `run.sh`, as SurgeNet's `run.sh` does.
