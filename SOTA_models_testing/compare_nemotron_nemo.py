"""Compare two Nemotron 3.5 ASR implementations on the same utterances:
our Transformers adapter (bench.py --adapter nemotron) vs NVIDIA's NeMo
cache-aware streaming script. File based: no NeMo internals needed.

Steps
  1. python compare_nemotron.py export --manifest data/test_wer/manifest.jsonl \
         --out nemo_manifest.jsonl --lang cs-CZ
  2. run NeMo's script on nemo_manifest.jsonl (Linux/WSL2/Colab), same chunk size:
         python examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py \
             pretrained_name=nvidia/nemotron-3.5-asr-streaming-0.6b \
             dataset_manifest=nemo_manifest.jsonl batch_size=1 \
             target_lang=cs-CZ strip_lang_tags=true att_context_size=[56,6] \
             output_path=nemo_out
     ([56,6] = 560 ms; [56,0]=80, [56,1]=160, [56,3]=320, [56,13]=1120 ms.
      model_path=<file.nemo> works instead of pretrained_name.)
     The script writes nemo_out/streaming_out_<model>_<manifest name>.json: one JSON
     record per line, in manifest order, with pred_text, text and wer (no audio path).
     Note: without target_lang it uses language auto-detection, and without
     strip_lang_tags=true the output contains tags like <cs-CZ>.
  3. python bench.py --adapter nemotron --native-ms 560 --chunk-ms 80 \
         --manifest data/test_wer/manifest.jsonl --out results_nemotron_560
  4. python compare_nemotron.py compare --manifest data/test_wer/manifest.jsonl \
         --hyp results_nemotron_560_hyp.jsonl --chunk-ms 80 --nemo-out nemo_out

Reports WER of each implementation against the reference text, and how much
the two transcripts differ from each other (the number that matters).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench import SR, align, load_audio, normalize


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def cmd_export(a):
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for u in read_jsonl(a.manifest):
            dur = len(load_audio(u["audio"])) / SR
            f.write(json.dumps({"audio_filepath": str(Path(u["audio"]).resolve()),
                                "duration": round(dur, 3), "text": u["text"],
                                "target_lang": a.lang}, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} entries to {a.out}")


LANG_TAG = re.compile(r"\s*<[a-z]{2}-[A-Z]{2}>")   # same default pattern as NeMo's script


def strip_tags(t):
    return LANG_TAG.sub("", t)


def load_nemo(path, manifest):
    """NeMo script output -> {id: prediction}. Records have no audio path, so they
    are matched by position and checked against the reference text."""
    p = Path(path)
    if p.is_dir():
        found = sorted(p.glob("streaming_out_*.json"))
        if len(found) != 1:
            raise SystemExit(f"expected exactly one streaming_out_*.json in {p}, found {len(found)}")
        p = found[0]
    recs = read_jsonl(p)
    out = {}
    if all("audio_filepath" in r for r in recs):
        for r in recs:
            out[Path(r["audio_filepath"]).stem] = next(v for k, v in r.items() if k.startswith("pred"))
        return out
    if len(recs) != len(manifest):
        raise SystemExit(f"{len(recs)} NeMo records but {len(manifest)} manifest entries: "
                         "the script may have failed part way, or was run on another manifest")
    for k, (u, r) in enumerate(zip(manifest, recs)):
        if "text" in r and r["text"] != u["text"]:
            raise SystemExit(f"record {k}: reference text differs from our manifest "
                             "(wrong manifest, or the script's order changed)")
        key = next((c for c in r if c.startswith("pred")), None)
        if key is None:
            raise SystemExit(f"no prediction field in record {k}: {list(r)}")
        out[u["id"]] = r[key]
    return out


def wer(ref, hyp):
    r, h = normalize(strip_tags(ref)).split(), normalize(strip_tags(hyp)).split()
    e, _ = align(r, h)
    return e, len(r)


def cmd_compare(a):
    manifest = read_jsonl(a.manifest)
    refs = {u["id"]: u["text"] for u in manifest}
    ours = {h["id"]: h["hyp"] for h in read_jsonl(a.hyp)
            if a.chunk_ms is None or h["chunk_ms"] == a.chunk_ms}
    nemo = load_nemo(a.nemo_out, manifest)
    ids = [i for i in refs if i in ours and i in nemo]
    print(f"{len(ids)} utterances in common (reference {len(refs)}, ours {len(ours)}, NeMo {len(nemo)})")
    if not ids:
        raise SystemExit("no common utterance ids")

    tot = {"ours": [0, 0], "nemo": [0, 0], "diff": [0, 0]}
    rows, identical = [], 0
    for i in ids:
        eo, n = wer(refs[i], ours[i]); en, _ = wer(refs[i], nemo[i]); ed, nd = wer(nemo[i], ours[i])
        for k, e, m in (("ours", eo, n), ("nemo", en, n), ("diff", ed, nd)):
            tot[k][0] += e; tot[k][1] += m
        identical += normalize(strip_tags(ours[i])) == normalize(strip_tags(nemo[i]))
        rows.append((ed, i))
    pct = lambda k: 100 * tot[k][0] / max(1, tot[k][1])
    print(f"WER vs reference   ours (Transformers): {pct('ours'):6.2f}%   NeMo script: {pct('nemo'):6.2f}%")
    print(f"ours vs NeMo (NeMo as reference): {pct('diff'):6.2f}% word differences; "
          f"{identical}/{len(ids)} transcripts identical")
    for ed, i in sorted(rows, reverse=True)[: a.show]:
        if ed:
            print(f"\n[{i}] {ed} word differences\n  ref : {refs[i]}\n  ours: {ours[i]}\n  nemo: {nemo[i]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="our manifest -> NeMo manifest")
    ex.add_argument("--manifest", required=True)
    ex.add_argument("--out", required=True)
    ex.add_argument("--lang", default="cs-CZ")
    ex.set_defaults(func=cmd_export)
    cp = sub.add_parser("compare", help="compare transcripts of the two implementations")
    cp.add_argument("--manifest", required=True)
    cp.add_argument("--hyp", required=True, help="<out>_hyp.jsonl written by bench.py")
    cp.add_argument("--chunk-ms", type=int, default=None, help="feed chunk used in the bench.py run")
    cp.add_argument("--nemo-out", required=True,
                    help="the NeMo script's output_path folder (or the streaming_out_*.json file)")
    cp.add_argument("--show", type=int, default=5, help="show this many most different utterances")
    cp.set_defaults(func=cmd_compare)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
