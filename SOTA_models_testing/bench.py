"""Streaming ASR latency + WER benchmark with a simulated real-time clock.

Every model is wrapped in the same StreamingASR interface and fed the same
audio in fixed-size chunks. Chunk k "arrives" when its last sample would have
been recorded (virtual time), a single worker processes chunks in order, and
the measured wall-clock compute time of each call advances the virtual clock.
If a model is slower than real time, a queue builds up and latency grows,
exactly as it would in a live system. No sleeping is needed, so runs are fast
and reproducible.

Manifest (JSONL), one utterance per line:
  {"id": "u1", "audio": "path.wav", "text": "reference transcript",
   "words": [{"w": "slovo", "end": 1.23}, ...]}     # "words" is optional
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import re
import statistics
import time
import unicodedata
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

import numpy as np

SR = 16000


# --------------------------------------------------------------------------
# Adapter interface
# --------------------------------------------------------------------------
class StreamingASR(ABC):
    name = "base"

    @abstractmethod
    def reset(self) -> None:
        """Clear all per-utterance state (called before every stream)."""

    @abstractmethod
    def process(self, chunk: np.ndarray, is_last: bool) -> str:
        """Feed one float32 mono 16 kHz chunk.

        Return the CUMULATIVE hypothesis so far (committed + partial text).
        On is_last=True the adapter must flush and return the final text.
        """

    def sync(self) -> None:
        """Block until async work (e.g. GPU kernels) is finished."""


# --------------------------------------------------------------------------
# Text normalisation + alignment
# --------------------------------------------------------------------------
def normalize(text: str) -> str:
    """Lowercase, NFC, strip punctuation, keep Czech diacritics.

    NOTE: numbers are NOT converted (e.g. "21" vs "dvacet jedna"). Decide on a
    policy for your thesis and apply it to references and hypotheses alike.
    """
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def align(ref: list[str], hyp: list[str]):
    """Levenshtein distance + list of exactly matching (ref_idx, hyp_idx)."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(
                d[i - 1, j] + 1,
                d[i, j - 1] + 1,
                d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]),
            )
    i, j, matches = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] == hyp[j - 1]:
                matches.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return int(d[n, m]), matches[::-1]


# --------------------------------------------------------------------------
# Streaming runner (virtual clock)
# --------------------------------------------------------------------------
@dataclass
class Step:
    arrival: float   # when the chunk's last sample was available (s)
    start: float     # when processing started (>= arrival, queueing)
    finish: float    # when the hypothesis was emitted (s, virtual time)
    compute: float   # measured wall-clock compute for this call (s)
    text: str


def run_stream(asr: StreamingASR, audio: np.ndarray, chunk_ms: int):
    asr.reset()
    n = int(SR * chunk_ms / 1000)
    n_chunks = max(1, -(-len(audio) // n))
    steps: list[Step] = []
    free_at = 0.0
    gc.collect()
    gc.disable()  # avoid GC pauses landing inside a timed call
    try:
        for k in range(n_chunks):
            chunk = audio[k * n:(k + 1) * n]
            arrival = min((k + 1) * n, len(audio)) / SR
            t0 = time.perf_counter()
            text = asr.process(chunk, k == n_chunks - 1)
            asr.sync()
            compute = time.perf_counter() - t0
            start = max(arrival, free_at)
            free_at = start + compute
            steps.append(Step(arrival, start, free_at, compute, text))
    finally:
        gc.enable()
    return steps, len(audio) / SR


def stable_word_times(steps: list[Step]):
    """For each word position, the time it last changed = when it became stable.

    Handles models that revise partial hypotheses: a word only counts as
    emitted once it never changes again.
    """
    words: list[str] = []
    stable: list[float] = []
    for s in steps:
        new = normalize(s.text).split()
        for i, w in enumerate(new):
            if i >= len(words) or words[i] != w:
                if i < len(stable):
                    stable[i] = s.finish
                else:
                    stable.append(s.finish)
        stable = stable[:len(new)]
        words = new
    return words, stable


# --------------------------------------------------------------------------
# Per-utterance metrics
# --------------------------------------------------------------------------
def pct(values, q):
    return float(np.percentile(values, q)) if len(values) else float("nan")


def evaluate(utt: dict, steps: list[Step], dur: float):
    hyp, stable = stable_word_times(steps)

    if utt.get("words"):
        pairs = [(sub, float(w["end"]))
                 for w in utt["words"] for sub in normalize(w["w"]).split()]
        ref = [w for w, _ in pairs]
        ref_end = [e for _, e in pairs]
    else:
        ref = normalize(utt["text"]).split()
        ref_end = None

    errs, matches = align(ref, hyp)
    computes = [s.compute for s in steps]
    first_emit = next((s.finish for s in steps if s.text.strip()), float("nan"))

    row = {
        "id": utt["id"],
        "audio_s": dur,
        "n_chunks": len(steps),
        "ref_words": len(ref),
        "errors": errs,
        "rtf": sum(computes) / dur,
        "chunk_compute_p50_ms": 1000 * pct(computes, 50),
        "chunk_compute_p95_ms": 1000 * pct(computes, 95),
        "chunk_compute_max_ms": 1000 * max(computes),
        "queue_delay_max_ms": 1000 * max(s.start - s.arrival for s in steps),
        # time from the last audio sample until the final transcript exists
        "final_latency_ms": 1000 * (steps[-1].finish - dur),
        "first_emit_s": first_emit,
    }

    word_lat = []
    if ref_end is not None:
        word_lat = [stable[j] - ref_end[i] for i, j in matches]
        if word_lat:
            row["first_word_latency_ms"] = 1000 * word_lat[0]
            row["word_lat_p50_ms"] = 1000 * pct(word_lat, 50)
            row["word_lat_p90_ms"] = 1000 * pct(word_lat, 90)
    return row, word_lat


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
def _ffmpeg_decode(path: str) -> np.ndarray:
    import subprocess
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1",
                        "-ar", str(SR), "-"], capture_output=True, check=True)
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def load_audio(path: str) -> np.ndarray:
    try:
        import soundfile as sf
        x, sr = sf.read(path, dtype="float32", always_2d=False)
    except ImportError:  # no soundfile: stdlib for WAV, ffmpeg for everything else (flac, mp3, ...)
        if not path.lower().endswith(".wav"):
            return np.ascontiguousarray(_ffmpeg_decode(path), dtype=np.float32)
        with wave.open(path, "rb") as w:
            sr, ch = w.getframerate(), w.getnchannels()
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            x = (x.reshape(-1, ch) / 32768.0).astype(np.float32)
            x = x if ch > 1 else x[:, 0]
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def resolve_audio(audio: str, manifest_dir: Path, audio_root: str | None = None) -> Path:
    """Find the audio file. Manifests store paths relative to their own folder; old
    manifests with absolute (possibly Windows) paths are healed by looking for
    <manifest folder>/wav/<file name>, so a manifest survives a move (e.g. into WSL)."""
    p = Path(audio)
    candidates = [p, manifest_dir / p, manifest_dir / "wav" / PureWindowsPath(audio).name]
    if audio_root:                       # manifests that store paths relative to the dataset root
        candidates.insert(1, Path(audio_root) / p)
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"audio not found: {audio} (tried {[str(c) for c in candidates]})")


def load_manifest(path: str, max_utts: int | None, audio_root: str | None = None):
    """Read a JSONL manifest. Accepted fields: id, text, and the audio location under
    'audio' or 'path' (relative to --audio-root, the manifest folder, or absolute).
    If the record has 'norm_text' (an already normalised reference), it is used as the
    reference text and the original is kept as 'text_raw'."""
    utts = []
    manifest_dir = Path(path).resolve().parent
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            u = json.loads(line)
            u["audio"] = u.get("audio") or u["path"]
            if u.get("norm_text"):
                u["text_raw"], u["text"] = u.get("text"), u["norm_text"]
            u["_audio"] = load_audio(str(resolve_audio(u["audio"], manifest_dir, audio_root)))  # pre-load: no disk I/O in timing
            if len(u["_audio"]) < SR // 10:      # empty / truncated file: skip instead of crashing
                print(f"WARNING: skipping {u['id']}: audio shorter than 0.1 s ({u['audio']})")
                continue
            utts.append(u)
            if max_utts and len(utts) >= max_utts:
                break
    return utts


def env_info(device: str) -> dict:
    info = {"device": device}
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    for pkg in ("nemo", "transformers", "faster_whisper", "vosk"):
        try:
            info[pkg] = getattr(__import__(pkg), "__version__", "unknown")
        except Exception:
            pass
    return info


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--adapter", required=True, help="see adapters.build()")
    ap.add_argument("--audio-root", default=None,
                    help="folder that the manifest's audio paths are relative to (e.g. the dataset root)")
    ap.add_argument("--model-id", default=None,
                    help="whisper: model size (default large-v3); w2v2: Hugging Face repo id or folder "
                         "(required); vosk: model folder (required); parakeet/nemotron: has a default")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk-ms", type=int, nargs="+", default=[160, 320, 640])
    ap.add_argument("--step-ms", type=int, default=1000,
                    help="re-decode interval for offline models wrapped for streaming")
    ap.add_argument("--native-ms", type=int, default=560,
                    help="Nemotron streaming latency preset (80/320/560/1120); run one value per --out")
    ap.add_argument("--language", default="cs-CZ", help="language prompt for Nemotron")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=3, help="untimed warm-up utterances")
    ap.add_argument("--max-utts", type=int, default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    from adapters import build
    asr = build(args.adapter, args)
    utts = load_manifest(args.manifest, args.max_utts, args.audio_root)
    print(f"{len(utts)} utterances, adapter={asr.name}")

    rows, pooled, hyps = [], {}, []
    for chunk_ms in args.chunk_ms:
        for u in utts[: args.warmup]:                      # warm-up, discarded
            run_stream(asr, u["_audio"], chunk_ms)
        pool = pooled.setdefault(chunk_ms, [])
        for rep in range(args.repeats):
            for u in utts:
                steps, dur = run_stream(asr, u["_audio"], chunk_ms)
                row, wl = evaluate(u, steps, dur)
                row.update(model=asr.name, chunk_ms=chunk_ms, rep=rep)
                rows.append(row)
                if rep == 0:  # final transcript, for error analysis / comparing implementations
                    hyps.append({"id": u["id"], "model": asr.name, "chunk_ms": chunk_ms,
                                 "hyp": steps[-1].text})
                pool.extend(wl)
        print(f"  chunk {chunk_ms} ms done")

    # per-utterance CSV
    keys = sorted({k for r in rows for k in r})
    with open(f"{args.out}_utterances.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    with open(f"{args.out}_hyp.jsonl", "w", encoding="utf-8") as f:
        for h in hyps:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")

    # summary per chunk size
    summary = {"env": env_info(args.device), "model": asr.name, "results": {}}
    for chunk_ms in args.chunk_ms:
        rs = [r for r in rows if r["chunk_ms"] == chunk_ms]
        r0 = [r for r in rs if r["rep"] == 0]               # WER: deterministic, use rep 0
        s = {
            "wer": sum(r["errors"] for r in r0) / max(1, sum(r["ref_words"] for r in r0)),
            "rtf_median": statistics.median(r["rtf"] for r in rs),
            "final_latency_ms_p50": pct([r["final_latency_ms"] for r in rs], 50),
            "final_latency_ms_p95": pct([r["final_latency_ms"] for r in rs], 95),
            "chunk_compute_ms_p50": pct([r["chunk_compute_p50_ms"] for r in rs], 50),
            "chunk_compute_ms_max": max(r["chunk_compute_max_ms"] for r in rs),
            "queue_delay_ms_max": max(r["queue_delay_max_ms"] for r in rs),
        }
        wl = pooled[chunk_ms]
        if wl:
            s["word_latency_ms_p50"] = 1000 * pct(wl, 50)
            s["word_latency_ms_p90"] = 1000 * pct(wl, 90)
        summary["results"][chunk_ms] = s
        print(f"chunk {chunk_ms:>5} ms: " + ", ".join(f"{k}={v:.3f}" for k, v in s.items()))

    Path(f"{args.out}_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
