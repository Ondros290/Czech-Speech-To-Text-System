"""
Example
  python evaluate_models.py --adapter vosk --model-id models/vosk-model-small-cs-0.4-rhasspy ^
      --device cpu --manifest data/test_wer/manifest.jsonl --chunk-out-frames 4 ^
      --ids-from runs/mymodel/hypotheses.jsonl --out runs/vosk
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bench
from bench import SR, normalize, run_stream


def edit_distance(a, b) -> int:
    """Levenshtein distance between two sequences (word lists or strings)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def evaluate(asr, utts, out_dir, chunk_out_frames=4, repeats=1, warmup=0,
             device="cpu", dropped_oov=0, ref_override=None):

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chunk_ms = 40 * chunk_out_frames

    for u in utts[:warmup]:                       # untimed: CUDA kernels, caches, lazy init
        run_stream(asr, u["_audio"], chunk_ms)

    w_err = w_tot = c_err = c_tot = 0
    dur_tot = 0.0
    number_of_utterances = 0
    all_times, finals, queues, word_lat = [], [], [], []

    with open(out_dir / "hypotheses.jsonl", "w", encoding="utf-8") as f:
        for u in utts:
            dur = len(u["_audio"]) / SR
            ref = (ref_override or {}).get(u["id"]) or normalize(u["text"])

            for rep in range(repeats):
                steps, _ = run_stream(asr, u["_audio"], chunk_ms)
                times = [s.compute for s in steps]
                all_times.extend(times)
                finals.append(1000 * (steps[-1].finish - dur))
                queues.append(1000 * max(s.start - s.arrival for s in steps))
                if u.get("words"):
                    _, wl = bench.evaluate(u, steps, dur)
                    word_lat.extend(wl)
                if rep:
                    continue

                hyp_raw = steps[-1].text
                hypothesis = normalize(hyp_raw)
                dur_tot += dur
                we = edit_distance(ref.split(), hypothesis.split())
                w_err += we
                w_tot += len(ref.split())
                ce = edit_distance(ref, hypothesis)
                c_err += ce
                c_tot += len(ref)
                f.write(json.dumps({
                    "id": u["id"], "speaker": u.get("speaker"), "dur": dur,
                    "ref": ref, "hyp": hypothesis,
                    "word_errors": we, "word_count": len(ref.split()),
                    "char_errors": ce, "char_count": len(ref),
                    "n_chunks": len(times), "max_chunk_ms": 1000 * max(times),
                    "hyp_raw": hyp_raw, "final_latency_ms": finals[-1],
                    "queue_delay_max_ms": queues[-1]}, ensure_ascii=False) + "\n")
                f.flush()
                number_of_utterances += 1

    ts = sorted(all_times)
    summary = {
        "n_utterances": number_of_utterances, "hours": dur_tot / 3600,
        "dropped_oov": dropped_oov,                # here: utterances excluded by --ids-from
        "wer": w_err / max(w_tot, 1), "cer": c_err / max(c_tot, 1),
        "word_errors": w_err, "words": w_tot,
        "char_errors": c_err, "chars": c_tot,
        "chunk_out_frames": chunk_out_frames, "chunk_ms": chunk_ms,
        "timing_includes_featurizer": True,
        "rtf": sum(all_times) / max(dur_tot * repeats, 1e-9),
        "chunk_compute_ms_mean": 1000 * sum(ts) / len(ts),
        "chunk_compute_ms_p95": 1000 * ts[int(0.95 * (len(ts) - 1))],
        "chunk_compute_ms_max": 1000 * ts[-1],
        "late_chunk_fraction": sum(t * 1000 > chunk_ms for t in ts) / len(ts),
        "n_chunks": len(ts),
        # extra keys (not in the thesis model's summary)
        "model": asr.name, "repeats": repeats,
        "final_latency_ms_p50": bench.pct(finals, 50), "final_latency_ms_p95": bench.pct(finals, 95),
        "queue_delay_ms_max": max(queues),
        "env": bench.env_info(device),
    }
    if word_lat:
        summary["word_latency_ms_p50"] = 1000 * bench.pct(word_lat, 50)
        summary["word_latency_ms_p90"] = 1000 * bench.pct(word_lat, 90)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print(f"{asr.name} @ {chunk_ms} ms | WER: {summary['wer']:.2%}| CER: {summary['cer']:.2%}")
    return summary


def read_ids(path):
    """ids (and refs, if present) from a hypotheses.jsonl, or a plain text file of ids."""
    ids, refs = [], {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            r = json.loads(line)
            ids.append(r["id"])
            if "ref" in r:
                refs[r["id"]] = r["ref"]
        else:
            ids.append(line)
    return ids, refs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--audio-root", default=None,
                    help="folder that the manifest's 'path' values are relative to (the dataset root)")
    ap.add_argument("--adapter", required=True, help="vosk | whisper | w2v2 | parakeet | nemotron | dummy")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--chunk-out-frames", type=int, nargs="+", default=[4],
                    help="feed chunk = 40 ms x this (thesis model convention); 4 -> 160 ms")
    ap.add_argument("--step-ms", type=int, default=1000, help="re-decode interval of the offline models")
    ap.add_argument("--native-ms", type=int, default=560, help="Nemotron streaming preset")
    ap.add_argument("--language", default="cs-CZ")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--ids-from", default=None,
                    help="hypotheses.jsonl of the thesis model (or a text file of ids): evaluate "
                         "exactly these utterances, and use its 'ref' as the reference if present")
    ap.add_argument("--max-utts", type=int, default=None)
    """ ap.add_argument("--subset-hours", type=float, default=None,
                    help="evaluate a random subset of about this many hours (speaker-balanced, reproducible); "
                         "applied after --ids-from")
    ap.add_argument("--subset-seed", type=int, default=1) """
    
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from adapters import build
    asr = build(args.adapter, args)
    utts = bench.load_manifest(args.manifest, args.max_utts, args.audio_root)

    dropped, ref_override = 0, None
    if args.ids_from:
        ids, refs = read_ids(args.ids_from)
        wanted = set(ids)
        before = len(utts)
        utts = [u for u in utts if u["id"] in wanted]
        dropped = before - len(utts)
        print(f"--ids-from: {len(utts)} of {len(wanted)} requested utterances found in the manifest "
              f"({dropped} manifest utterances excluded)")
        if not utts:
            raise SystemExit("no utterance ids in common; the id schemes of the two sets differ")
        if refs:
            ref_override = refs
            diff = sum(normalize(u["text"]) != refs[u["id"]] for u in utts if u["id"] in refs)
            print(f"using the thesis model's references; {diff} differ from the normalised manifest text")
    print(f"{len(utts)} utterances, adapter={asr.name}")

    for cof in args.chunk_out_frames:
        evaluate(asr, utts, Path(args.out) / f"chunk_{40 * cof}ms", cof, args.repeats,
                 args.warmup, args.device, dropped, ref_override)


if __name__ == "__main__":
    main()
