import torch
import argparse
from pathlib import Path
import soundfile as sf
import torchaudio.functional as AF
from torch.utils.data import DataLoader, Dataset
import time

import json
from datetime import datetime
from model import CNN, Transformer, Decoder
from train import MODELS, edit_distance, MetricLogger
from data import LogMelFeaturizer, load_vocab, TARGET_SR, index_path, read_index, AUDIO_DIR, CzechSpeechDS, collate_function


class Inference:
    def __init__(self, model, weights_path, featurizer, device):
        
        self.device = device
        self.featurizer = featurizer

        # Load model architecture and trained weights
        
        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
        
        vocab = checkpoint["vocab"]
        
        self.model = MODELS[model](vocab)
            
        self.decoder = Decoder(vocab)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        
        self.model.to(self.device)
        self.model.eval()
    
    @torch.inference_mode()
    def transcribe(self, wav_path):
        
        wav,sr = sf.read(wav_path, dtype="float32")
        
        if wav.ndim > 1: # stereo -> mono
            wav = wav.mean(axis=1)
            
        wav = torch.from_numpy(wav)
        
        if sr != TARGET_SR:
            wav = AF.resample(wav, orig_freq=sr, new_freq=TARGET_SR)
        
        features = self.featurizer(wav.unsqueeze(0))
        
        feat_len = torch.tensor([features.size(0)])
        
        log_probabilities, output_lengths = self.model(
            features.unsqueeze(0).to(self.device),
            feat_len.to(self.device),
        )
        
        hypothesis = self.decoder.greedy_decode(log_probabilities[0].cpu(), output_lengths[0].item())
        
        return hypothesis
    
    def _now(self):
        if torch.device(self.device).type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()
    
    @torch.inference_mode()
    def evaluate(self, batch_size, workers):
        
        test_ds = CzechSpeechDS("test", self.featurizer)
        
        assert test_ds.vocab == self.decoder.vocab
        
        test_loader = DataLoader(test_ds, batch_size=batch_size,
                            shuffle=False, num_workers=workers, collate_fn=collate_function)
        
        w_err = w_tot = c_err = c_tot = 0
        tot_comp = 0
        dur_tot = 0
        batch_number = 0
        i = 0
        
        with open(out_dir / "hypotheses.jsonl", "w", encoding="utf-8") as f:
            for features, f_lens, target_tokens, target_lengths in test_loader:
                t0 = self._now()
                
                log_probabilities, output_lengths = self.model(features.to(self.device), f_lens)
                
                tot_comp += self._now() - t0
                
                refs = self.decoder.decode_targets(target_tokens, target_lengths)
                            
                for k, ref in enumerate(refs):
                    hypothesis = self.decoder.greedy_decode(log_probabilities[k].cpu(), output_lengths[k].item())
                    
                    rec = test_ds.samples[i + k]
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
                                    "char_errors": ce, "char_count": len(ref)},
                                   ensure_ascii=False) + "\n")
                    
                i += len(refs)

        metrics = {
            "wer": w_err / max(w_tot, 1),
            "cer": c_err / max(c_tot, 1),
            "t_comp":tot_comp,
            "rtf": tot_comp / max(dur_tot, 1e-9),
            "word_errors": w_err, "words": w_tot,
            "char_errors": c_err, "chars": c_tot,
        }
        
        print(f"WER: {metrics['wer']:.2%}| CER: {metrics['cer']:.2%}")
        
        return metrics
    
        
    
if __name__ == "__main__":
    
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default="cnn")
    common.add_argument("--device", type=str, default="cpu")
    common.add_argument("--weights_path", type=str, required=True)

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
    predictor = Inference(model, weights_path, featurizer, device)    
    
    
    if args.cmd == "eval":     
        
        
        
        run = Path(args.weights_path).parent.name
        
        out_dir = Path(args.out or f"results/{run}__test")
        
        logger = MetricLogger(out_dir)
        
        metrics = predictor.evaluate(args.bs, args.workers)
        
        
        metrics.update({
            "weights": args.weights_path, "model": args.model,
            "device": args.device, "timestamp": datetime.now().isoformat(timespec="seconds"),
        })
        
        json.dumps(metrics, ensure_ascii=False, indent=1)
        
        
    if args.cmd == "single":
        
        text = predictor.transcribe(args.audio_path)
        print("Transcription:", text)