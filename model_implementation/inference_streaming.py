import torch
from train_streaming import MODELS, edit_distance
from model_streaming import Decoder

import argparse
import math
import soundfile as sf
import torchaudio.functional as AF
import time
import json
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from datetime import datetime

from data_streaming import TARGET_SR
from data_streaming import LogMelFeaturizer, CzechSpeechDS, collate_function, read_index, index_path


SAMPLES_PER_OUT = 640 # equals 4 frames (SR = 16000, hop 160)
SILENCE = math.log(1e-6)  # featurizer's floor
FEATS_PER_OUT = 4 

def prepare_features(feats, step):
    # PADDING 
    T = feats.size(1)
    extra = (-T) % step
    if extra:
        feats = torch.cat([feats, torch.full((1, extra, feats.size(2)), SILENCE)], dim=1)
    return feats

def prepare_audio(wav, chunk_samples):
    # PADDING
    n = wav.size(1)
    extra = (-n) % chunk_samples
    return torch.cat([wav, torch.zeros(1, extra)], dim=1) if extra else wav

class Inference_Stream:
    def __init__(self, model, weights_path, featurizer, device, stats_path):
        
        self.device = torch.device(device)
        self.featurizer = featurizer

        # Load model architecture and trained weights
        
        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
        
        self.vocab = checkpoint["vocab"]
        
        config = checkpoint.get("model_config", {})
        
        self.model = MODELS[model](self.vocab, stats_path, **config)
  
        self.model.load_state_dict(checkpoint["model_state_dict"])
        
        if model == "transformer":
            self.chunk = getattr(self.model, "chunk", None)
        else:
            self.chunk = None
        
        self.model.to(self.device)
        self.model.eval()
        
    def _now(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

        
    def run_stream(self, wav_path, chunk_out_frames=8):
        
        samples = SAMPLES_PER_OUT * chunk_out_frames
        # sr = 16000 -> 640 is 40 ms, mel spect. hop length is 160 samples - produces frame every 10 ms,
        # x4 -> because of downsampling by 4 (4 feature frames collapse into 1 frame)
        wav,sr = sf.read(wav_path, dtype="float32")
                
        if wav.ndim > 1: # stereo -> mono
            wav = wav.mean(axis=1)
            
        wav = torch.from_numpy(wav)
        
        if sr != TARGET_SR:
            wav = AF.resample(wav, orig_freq=sr, new_freq=TARGET_SR)
            
        wav = wav.unsqueeze(0)
        
        wav = prepare_audio(wav, samples)
            
        state = self.model.init_state(device=self.device)
        decoder = Decoder(self.vocab)
        buffer = self.featurizer.init_state()
        
        pieces, times = [], []
            
        for start in range(0, wav.size(1), samples):
            
            
            wav_chunk = wav[0,start:start+samples]
            
            t0 = self._now()
            
            features, buffer = self.featurizer.step(wav_chunk, buffer)
            
            log_probabilities, state = self.model.step(features.unsqueeze(0).to(self.device), state)
            
            hypothesis = decoder.greedy_decode_step(log_probabilities[0].cpu())
            
            times.append(self._now() - t0)
            
            if hypothesis:
                pieces.append(hypothesis)
                print(hypothesis, end="", flush=True)
                
        return "".join(pieces), times

    
    @torch.inference_mode()
    def evaluate(self, out_dir, chunk_out_frames=4):
        test_ds = CzechSpeechDS("test", self.featurizer)
        
        decoder = Decoder(self.vocab)
               
        assert test_ds.vocab == self.vocab
        
        indices = list(range(len(test_ds)))
        
        test_loader = DataLoader(test_ds, batch_size=1,
                            shuffle=False, num_workers=0, collate_fn=collate_function)
        
        w_err = w_tot = c_err = c_tot = 0
        dur_tot = 0
        step = FEATS_PER_OUT * chunk_out_frames
        chunk_ms = 40 * chunk_out_frames
        number_of_utterances = 0
        
        all_times = []
        
        with open(out_dir / "hypotheses.jsonl", "w", encoding="utf-8") as f:
            for i, (features, f_lens, target_tokens, target_lengths) in enumerate(test_loader):
                
                state = self.model.init_state(device = self.device)
                
                ref = "".join(self.vocab[t] for t in target_tokens.tolist())
                rec = test_ds.samples[indices[i]] 
                
                features = prepare_features(features, step)
                
                decoder.reset()
                
                text, times = [], []
                
                for k in range(0, features.size(1), step):
                    t0 = self._now()
                    x = features[:, k:k+step].to(self.device)
                    log_probs, state = self.model.step(x, state)
                    text.append(decoder.greedy_decode_step(log_probs[0].cpu()))
                    times.append(self._now() - t0)
                hypothesis = "".join(text)
                                                                    
                dur_tot += rec["dur"]
                
                we = edit_distance(ref.split(), hypothesis.split())
                w_err += we
                w_tot += len(ref.split())
                ce = edit_distance(ref, hypothesis)
                c_err += ce
                c_tot += len(ref)
                
                f.write(json.dumps({"id": rec["id"], "speaker": rec["speaker"], "dur": rec["dur"],
                                "ref": ref, "hyp": hypothesis,
                                "word_errors": we, "word_count": len(ref.split()),
                                "char_errors": ce, "char_count": len(ref),
                                "n_chunks": len(times), "max_chunk_ms": 1000 * max(times)},
                                ensure_ascii=False) + "\n")
                f.flush()
                all_times.extend(times)
                number_of_utterances += 1
                
        ts = sorted(all_times)
        summary = {
            "n_utterances": number_of_utterances, "hours": dur_tot / 3600,
            "dropped_oov": len(read_index(index_path("test"))) - len(test_ds),
            "wer": w_err / max(w_tot, 1), "cer": c_err / max(c_tot, 1),
            "word_errors": w_err, "words": w_tot,
            "char_errors": c_err, "chars": c_tot,
            "chunk_out_frames": chunk_out_frames, "chunk_ms": chunk_ms,
            "timing_includes_featurizer": False,
            "rtf": sum(all_times) / dur_tot,
            "chunk_compute_ms_mean": 1000 * sum(ts) / len(ts),
            "chunk_compute_ms_p95": 1000 * ts[int(0.95 * (len(ts) - 1))],
            "chunk_compute_ms_max": 1000 * ts[-1],
            "late_chunk_fraction": sum(t * 1000 > chunk_ms for t in ts) / len(ts),
            "n_chunks": len(ts),
        }
        
        print(f"WER: {summary['wer']:.2%}| CER: {summary['cer']:.2%}")
        
        return summary
            

if __name__ == "__main__":
    
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default="cnn")
    common.add_argument("--device", type=str, default="cpu")
    common.add_argument("--weights_path", type=str, required=True)
    common.add_argument("--stats_path", type=str, required=True)
    common.add_argument("--chunk", type=int, default=4)

    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)

    ap = sub.add_parser("eval", parents=[common], help="evaluate whole testset")
    ap.add_argument("--out", default=None, help="output folder (default results/<run>__test)")
    ap.add_argument("--bs", default=16, type=int)
    ap.add_argument("--workers", default=6, type=int)

    c = sub.add_parser("single", parents=[common], help="transcribe single file")
    c.add_argument("--audio_path", type=str, required=True)
    
    args = a.parse_args()    
    
    model = args.model
    device = args.device
    weights_path = args.weights_path
    featurizer = LogMelFeaturizer()
    predictor = Inference_Stream(model, weights_path, featurizer, device, args.stats_path) 
    
    C = args.chunk
    if model == "transformer" and predictor.chunk and C != predictor.chunk:
        raise SystemExit(f"this model was built for chunk={predictor.chunk}; --chunk {C} would not "
                            "match the attention mask it was trained with")
    
    if args.cmd == "eval": 
        run = Path(args.weights_path).parent.name
                
        out_dir = Path(args.out or f"results/{run}__test")
                
        if predictor.chunk != None:
            summary = predictor.evaluate(out_dir,chunk_out_frames=predictor.chunk)
        else:
            summary = predictor.evaluate(out_dir)
        
        summary.update({
            "weights": args.weights_path, "model": args.model,
            "device": args.device, "timestamp": datetime.now().isoformat(timespec="seconds"),
        })
                
        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        
    if args.cmd == "single":
        if predictor.chunk != None:
            text, times = predictor.run_stream(args.audio_path, chunk_out_frames=predictor.chunk)
            print("Transcription:", text)
        else:
            text, times = predictor.run_stream(args.audio_path)
            print("Transcription:", text)