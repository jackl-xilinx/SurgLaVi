#!/usr/bin/env python3
"""
Inference benchmarking for SurgLaVi / SurgCLIP models.

Examples
--------
# Synthetic input, eager backend, results to screen
python inference.py --model SurgCLIP-B --data-source synthetic

# Folder of frames, inductor backend, CSV output
python inference.py --model SurgCLIP-B --backend inductor \
    --data-source folder --data-path /path/to/frames \
    --output results.csv --output-format csv

# Video file (stream), FP16
python inference.py --model SurgCLIP-B --data-source stream \
    --device-id /path/to/video.mp4 --half

# Single frame (image file), centered window
python inference.py --model SurgCLIP-B --data-source frame \
    --data-path /path/to/video01_000843.png
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

import surgclip
from surgclip import VideoPreprocessor

ALL_MODELS = ["SurgCLIP-B"]

ALL_BACKENDS = [
    "eager",
    "inductor",
    "inductor-reduce-overhead",
    "inductor-max-autotune",
]

# Default zero-shot labels (cholecystectomy phases)
_DEFAULT_LABELS = [
    "Prepares for surgery by inserting trocars into the patient's abdominal cavity",
    "Employs grasper and hook during calot triangle dissection, manipulating gallbladder",
    "Utilizes clipper to secure cystic duct and artery, followed by dissection using scissors",
    "Utilizes a hook to dissect the connective tissue, separating gallbladder from the liver",
    "Secures the removed gallbladder in the specimen bag during the packaging phase",
    "Employs suction and irrigation techniques to maintain a clear surgical field",
    "Handles the specimen bag during the retraction",
]

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


# ── Model loading ─────────────────────────────────────────────────────────────

def build_model(model_name: str, device: torch.device, half: bool, num_frames: int):
    """Return (model, preprocess, tokenizer)."""
    model, preprocess, tokenizer = surgclip.load(
        model_name, device=device, num_frames=num_frames
    )
    if half:
        model = model.half()
    return model, preprocess, tokenizer


# ── Backend compilation ───────────────────────────────────────────────────────

def apply_backend(model: torch.nn.Module, backend: str) -> torch.nn.Module:
    if backend == "eager":
        return model
    if backend == "inductor":
        return torch.compile(model, backend="inductor", dynamic=True)
    if backend == "inductor-reduce-overhead":
        return torch.compile(model, backend="inductor", mode="reduce-overhead", dynamic=True)
    if backend == "inductor-max-autotune":
        return torch.compile(model, backend="inductor", mode="max-autotune", dynamic=True)
    raise ValueError(f"Unknown backend: {backend!r}")


# ── Data sources ──────────────────────────────────────────────────────────────

def synthetic_batches(num_clips: int, num_frames: int, img_size: int,
                      batch_size: int, device: torch.device, half: bool):
    """Yield (video_tensor, metadata) of random noise without touching disk."""
    dtype = torch.float16 if half else torch.float32
    remaining = num_clips
    idx = 0
    while remaining > 0:
        n = min(batch_size, remaining)
        # (B, T, C, H, W)
        batch = torch.randn(n, num_frames, 3, img_size, img_size, dtype=dtype, device=device)
        yield batch, [f"synthetic_{i}" for i in range(idx, idx + n)]
        remaining -= n
        idx += n


def folder_batches(folder: str, num_frames: int, batch_size: int,
                   device: torch.device, half: bool):
    """
    Yield (video_tensor, list_of_anchor_paths) for every image in *folder*.
    Each image is treated as an anchor frame; VideoPreprocessor loads the
    temporal window around it.
    """
    paths = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in _IMAGE_EXTS)
    if not paths:
        raise RuntimeError(f"No images found in {folder!r}")

    proc = VideoPreprocessor(num_frames=num_frames, sample_rate=1, mode="centered")
    buf, buf_paths = [], []
    for p in paths:
        try:
            clip = proc(str(p))  # (1, T, C, H, W)
        except Exception as exc:
            print(f"Warning: skipping {p}: {exc}", file=sys.stderr)
            continue
        buf.append(clip.squeeze(0))       # (T, C, H, W)
        buf_paths.append(str(p))
        if len(buf) == batch_size:
            t = torch.stack(buf).to(device)  # (B, T, C, H, W)
            yield (t.half() if half else t), buf_paths
            buf, buf_paths = [], []

    if buf:
        t = torch.stack(buf).to(device)
        yield (t.half() if half else t), buf_paths


def frame_batches(frame_path: str, num_frames: int, device: torch.device, half: bool):
    """Yield a single (1, T, C, H, W) tensor for one anchor frame."""
    proc = VideoPreprocessor(num_frames=num_frames, sample_rate=1, mode="centered")
    clip = proc(frame_path).to(device)  # (1, T, C, H, W)
    yield (clip.half() if half else clip), [frame_path]


class StreamSource:
    """Reads frames from a video file or camera and yields single-clip tensors."""

    def __init__(self, source, num_frames: int, device: torch.device,
                 half: bool, max_frames: int):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open stream: {source!r}")
        self.num_frames = num_frames
        self.device = device
        self.half = half
        self.max_frames = max_frames

    @property
    def native_fps(self) -> float:
        return self.cap.get(cv2.CAP_PROP_FPS) or 0.0

    def __iter__(self):
        """Slide a window of num_frames over the stream; step by 1 frame."""
        buffer: list[Image.Image] = []
        count = 0
        emitted = 0
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            buffer.append(rgb)
            if len(buffer) > self.num_frames:
                buffer.pop(0)
            count += 1
            if len(buffer) == self.num_frames:
                proc = VideoPreprocessor(num_frames=self.num_frames, sample_type="uniform")
                clip = proc(buffer).to(self.device)  # (1, T, C, H, W)
                yield (clip.half() if self.half else clip), [f"frame_{count}"]
                emitted += 1
            if self.max_frames and emitted >= self.max_frames:
                break

    def release(self):
        self.cap.release()


# ── Timing helpers ────────────────────────────────────────────────────────────

class _CpuTimer:
    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed_ms = (time.perf_counter() - self._t0) * 1000.0


class _CudaTimer:
    def __enter__(self):
        self._start = torch.cuda.Event(enable_timing=True)
        self._end   = torch.cuda.Event(enable_timing=True)
        self._start.record()
        return self

    def __exit__(self, *_):
        self._end.record()
        torch.cuda.synchronize()
        self.elapsed_ms = self._start.elapsed_time(self._end)


def make_timer(device: torch.device):
    return _CudaTimer() if device.type == "cuda" else _CpuTimer()


# ── Output helpers ────────────────────────────────────────────────────────────

class ResultWriter:
    """Writes per-batch rows and a final summary."""

    def __init__(self, out, fmt: str, tee: bool):
        self._out = out
        self._fmt = fmt
        self._tee = tee
        if fmt == "csv":
            self._csv = csv.writer(out)
            self._csv.writerow(["batch_n", "latency_ms", "clips_per_sec"])

    def write_batch(self, batch_n: int, latency_ms: float):
        clips_per_sec = batch_n / (latency_ms / 1000.0)
        if self._fmt == "csv":
            self._csv.writerow([batch_n, f"{latency_ms:.3f}", f"{clips_per_sec:.2f}"])
        else:
            line = (f"  batch={batch_n:3d} | latency={latency_ms:8.2f} ms "
                    f"| {clips_per_sec:8.1f} clips/s")
            print(line, file=self._out)
            if self._tee:
                print(line)

    def write_summary(self, summary: dict):
        if self._fmt == "csv":
            self._out.write("\n")
            for k, v in summary.items():
                self._out.write(f"# {k}: {v}\n")
        else:
            lines = [
                "",
                "=" * 62,
                " BENCHMARK SUMMARY",
                "=" * 62,
                f"  Model            : {summary['model']}",
                f"  Backend          : {summary['backend']}",
                f"  Device           : {summary['device']}",
                f"  Precision        : {'fp16' if summary['half'] else 'fp32'}",
                f"  Num frames       : {summary['num_frames']}",
                f"  Batch size       : {summary['batch_size']}",
                f"  Total clips      : {summary['total_clips']}",
                f"  Total time       : {summary['total_time_s']:.3f} s",
                f"  Throughput       : {summary['throughput_clips_per_s']:.1f} clips/s",
                f"  Avg latency      : {summary['avg_latency_ms_per_clip']:.2f} ms / clip",
                f"  p50 latency      : {summary['p50_latency_ms']:.2f} ms / clip",
                f"  p95 latency      : {summary['p95_latency_ms']:.2f} ms / clip",
                f"  p99 latency      : {summary['p99_latency_ms']:.2f} ms / clip",
                "=" * 62,
            ]
            for line in lines:
                print(line, file=self._out)
                if self._tee:
                    print(line)


# ── Core benchmark loop ───────────────────────────────────────────────────────

def run_benchmark(model, tokens, data_iter, device, warmup: int,
                  writer: ResultWriter, args) -> dict:
    """Warm up, then time every batch. Returns summary dict."""

    print(f"Warming up ({warmup} batches) …", file=sys.stderr)
    warmed = 0
    for batch, _ in data_iter:
        with torch.no_grad():
            model(batch, tokens)
        warmed += 1
        if warmed >= warmup:
            break
    if device.type == "cuda":
        torch.cuda.synchronize()

    print("Benchmarking …", file=sys.stderr)
    total_clips = 0
    total_ms = 0.0
    per_clip_latencies: list[float] = []

    for batch, _ in data_iter:
        n = batch.shape[0]
        with make_timer(device) as t:
            with torch.no_grad():
                model(batch, tokens)
        lat_ms = t.elapsed_ms
        per_clip_ms = lat_ms / n

        total_clips += n
        total_ms += lat_ms
        per_clip_latencies.append(per_clip_ms)
        writer.write_batch(n, lat_ms)

    if total_clips == 0:
        print("WARNING: no clips were processed (all consumed by warmup?).",
              file=sys.stderr)
        return {}

    throughput = total_clips / (total_ms / 1000.0)
    lats = np.array(per_clip_latencies)

    return {
        "model":                    args.model,
        "backend":                  args.backend,
        "device":                   str(device),
        "half":                     args.half,
        "num_frames":               args.num_frames,
        "batch_size":               args.batch_size,
        "total_clips":              total_clips,
        "total_time_s":             round(total_ms / 1000.0, 4),
        "throughput_clips_per_s":   round(throughput, 2),
        "avg_latency_ms_per_clip":  round(float(lats.mean()), 3),
        "p50_latency_ms":           round(float(np.percentile(lats, 50)), 3),
        "p95_latency_ms":           round(float(np.percentile(lats, 95)), 3),
        "p99_latency_ms":           round(float(np.percentile(lats, 99)), 3),
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Benchmark SurgLaVi / SurgCLIP models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    g = p.add_argument_group("Model")
    g.add_argument("--model", required=True, choices=ALL_MODELS,
                   help="Which model to load and benchmark.")
    g.add_argument("--num-frames", type=int, default=16,
                   help="Number of frames per video clip.")
    g.add_argument("--labels", nargs="+", default=_DEFAULT_LABELS,
                   help="Zero-shot text labels for classification.")

    g = p.add_argument_group("Backend")
    g.add_argument("--backend", default="eager", choices=ALL_BACKENDS,
                   help="Inference backend.")

    g = p.add_argument_group("Data source")
    g.add_argument("--data-source", required=True,
                   choices=["folder", "frame", "stream", "synthetic"],
                   help=(
                       "'synthetic' generates random tensors; "
                       "'folder' loads anchor frames from disk (one clip per image); "
                       "'frame' runs a single anchor frame; "
                       "'stream' reads from a camera or video file."
                   ))
    g.add_argument("--data-path", default=None, metavar="PATH",
                   help="Image folder (folder), single frame path (frame), "
                        "or omit for synthetic.")
    g.add_argument("--device-id", default="0", metavar="INT_OR_PATH",
                   help="Camera index or video file path (stream only).")
    g.add_argument("--max-frames", type=int, default=500, metavar="N",
                   help="Max clips to emit from a stream source (0 = unlimited).")
    g.add_argument("--num-clips", type=int, default=500, metavar="N",
                   help="Number of synthetic clips to generate.")

    g = p.add_argument_group("Runtime")
    g.add_argument("--batch-size", type=int, default=1,
                   help="Batch size (stream/frame are always 1).")
    g.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                   help="Compute device.")
    g.add_argument("--warmup", type=int, default=5, metavar="N",
                   help="Batches to run before timing starts.")
    g.add_argument("--half", action="store_true",
                   help="Run inference in FP16.")

    g = p.add_argument_group("Output")
    g.add_argument("--output", default=None, metavar="FILE",
                   help="Write results to FILE (default: screen only).")
    g.add_argument("--output-format", default="text", choices=["text", "csv"],
                   help="Format of the output file.")

    return p.parse_args()


def main():
    args = parse_args()

    if args.data_source in ("folder", "frame") and not args.data_path:
        print(f"ERROR: --data-path is required for --data-source={args.data_source}",
              file=sys.stderr)
        sys.exit(1)

    device = torch.device(args.device)

    # ── Build model ───────────────────────────────────────────────────────────
    print(f"Loading model '{args.model}' …", file=sys.stderr)
    model, _preprocess, tokenizer = build_model(args.model, device, args.half, args.num_frames)

    print(f"Applying backend '{args.backend}' …", file=sys.stderr)
    model = apply_backend(model, args.backend)

    # ── Tokenize labels ───────────────────────────────────────────────────────
    print(f"Tokenizing {len(args.labels)} labels …", file=sys.stderr)
    tokens = surgclip.tokenize(args.labels, tokenizer, device=device)

    # ── Open output ───────────────────────────────────────────────────────────
    if args.output:
        out_file = open(args.output, "w",
                        newline="" if args.output_format == "csv" else None)
        tee = True
    else:
        out_file = sys.stdout
        tee = False

    writer = ResultWriter(out_file, args.output_format, tee)

    # ── Build data iterator ───────────────────────────────────────────────────
    stream_src = None

    if args.data_source == "synthetic":
        # Determine image resolution from model config
        img_size = 224
        print(f"Generating {args.num_clips} synthetic clips "
              f"({args.num_frames}×{img_size}×{img_size}) …", file=sys.stderr)
        def data_iter():
            yield from synthetic_batches(
                args.num_clips, args.num_frames, img_size,
                args.batch_size, device, args.half
            )

    elif args.data_source == "folder":
        def data_iter():
            yield from folder_batches(
                args.data_path, args.num_frames, args.batch_size, device, args.half
            )

    elif args.data_source == "frame":
        def data_iter():
            yield from frame_batches(args.data_path, args.num_frames, device, args.half)

    else:  # stream
        try:
            src = int(args.device_id)
        except ValueError:
            src = args.device_id
        stream_src = StreamSource(src, args.num_frames, device, args.half, args.max_frames)
        if stream_src.native_fps:
            print(f"Stream native FPS: {stream_src.native_fps:.1f}", file=sys.stderr)
        def data_iter():
            yield from stream_src

    # ── Run benchmark ─────────────────────────────────────────────────────────
    try:
        summary = run_benchmark(model, tokens, data_iter(), device, args.warmup, writer, args)
    finally:
        if stream_src:
            stream_src.release()

    if summary:
        writer.write_summary(summary)

    if args.output and out_file is not sys.stdout:
        out_file.close()
        print(f"\nResults written to: {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
