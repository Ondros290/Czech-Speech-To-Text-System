import torch
import torch.nn as nn
import argparse
import random
from pathlib import Path
import json, time
from data_streaming import CzechSpeechDS
from data_streaming import LogMelFeaturizer
from data_streaming import collate_function
from model_streaming import Decoder
from model_streaming import CNN, StreamingTransformer

from torch.utils.data import DataLoader, Subset
from datetime import datetime
import os



from data_streaming import N_MELS, BLANK_ID

def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]

class Trainer:
    def __init__(self, model, vocab, epochs, lr, train_loader, run_name, val_loader, *, weight_decay=1e-2, warmup_frac=0.15,
                 grad_clip=5.0, device="cpu", blank = BLANK_ID,
                 evaluator=None, stats_path=None):

        self.device = device
        if device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
            
        self.model = model.to(self.device)
        self.vocab = vocab
        
        self.best_score = float("inf")
        self.start_epoch = 0                  # 0 = fresh run; set by load(resume=True) 
        
        self.train_loader = train_loader
        self.decoder = Decoder(vocab)
        
        self.val_loader = val_loader
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.warmup_frac = warmup_frac
        self.grad_clip = grad_clip
        self.blank = blank
        self.evaluator = evaluator
        
        self.run_dir = Path("runs") / run_name
        self.ckpt_path = self.run_dir / "best.pt"
        self.last_path = self.run_dir/"last.pt"
        self.log = MetricLogger(self.run_dir, config={
            "model": type(model).__name__,
            "params": sum(p.numel() for p in model.parameters()),
            "epochs": epochs, "lr": lr, "weight_decay": weight_decay,
            "warmup_frac": warmup_frac, "grad_clip": grad_clip,
            "batch_size": train_loader.batch_size,
            "n_train": len(train_loader.dataset),
            "vocab_size": len(vocab),
        })
        

        self.ctc = nn.CTCLoss(blank, zero_infinity=True)
        
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr = self.lr, weight_decay = self.weight_decay)
  
        self.sched = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer, max_lr=self.lr, total_steps=self.epochs * len(self.train_loader), pct_start=self.warmup_frac)
        # policy for changing the learning rate - The 1cycle policy anneals the learning rate from an initial learning rate to some maximum learning rate 
        # and then from that maximum learning rate to some minimum learning rate much lower than the initial learning rate
        # changes the learning rate after every batch
        # pct start =  The percentage of the cycle (in number of steps) spent increasing the learning rate.
    
        

    def train_epoch(self, epoch, t0):
        
        self.model.train()
        total = 0.0
        num_batches = 0
        w_err = w_tot = c_err = c_tot = 0
        
        #n_ok = 0  # batches that actually updated the model
        n_skipped = 0  # batches skipped for a non-finite loss
        n_infeasible = 0  # clips CTC cannot align
        
        for features, feat_lens, target_tokens, target_lengths in self.train_loader:
            log_probabilities, output_lengths = self.model(features.to(self.device), feat_lens) # returns defined in the forward function in Model
            
            n_infeasible += (output_lengths.cpu() < target_lengths.cpu()).sum().item()
            
            loss = self.ctc(log_probabilities.transpose(0, 1), target_tokens, output_lengths, target_lengths)  
            
            if not torch.isfinite(loss):
                n_skipped += 1
                self.optimizer.zero_grad()
                self.sched.step()          # keep the LR schedule aligned with the step count
                continue
            
            num_batches += 1
            self.optimizer.zero_grad() # resets the gradients before processing the next batch
            loss.backward()
            # prevents exploding gradients by scaling down all parameter gradients proportionally 
            # if their combined L2 norm exceeds 5.0
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip) 
            
            self.optimizer.step()
            self.sched.step()
            total += loss.item()
            
            refs = self.decoder.decode_targets(target_tokens, target_lengths)
                        
            for k, ref in enumerate(refs):
                hypothesis = self.decoder.greedy_decode(log_probabilities[k].cpu(), output_lengths[k].item())
                
                w_err += edit_distance(ref.split(), hypothesis.split())
                w_tot += len(ref.split())
                c_err += edit_distance(ref, hypothesis)
                c_tot += len(ref)
            
        stats = {
            "train_loss": total / max(num_batches, 1),
            "train_wer": w_err / max(w_tot, 1),
            "train_cer": c_err / max(c_tot, 1),
            "lr": self.sched.get_last_lr()[0],
            "infeasible": n_infeasible,
            "skipped": n_skipped,
            "seconds": time.time() - t0,
        }
        print(f"epoch {epoch}  train CTC loss {stats['train_loss']:.3f} train WER {stats['train_wer']:.2%} train CER {stats['train_cer']:.3%}")
        return stats
        

    @torch.no_grad()
    def validate(self, show=3):
        
        if self.val_loader is None: return {}
         
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        n_skipped = 0
        n_infeasible = 0 
        w_err = w_tot = c_err = c_tot = 0
        shown = 0
        
        for features, f_lens, target_tokens, target_lengths in self.val_loader:
            log_probabilities, output_lengths = self.model(features.to(self.device), f_lens)
            
            n_infeasible += (output_lengths.cpu() < target_lengths.cpu()).sum().item()
            
            loss = self.ctc(log_probabilities.transpose(0, 1), target_tokens, output_lengths, target_lengths) 
            
            if not torch.isfinite(loss):
                n_skipped += 1
                continue
            
            total_loss += loss.item() 
            num_batches += 1
            
            refs = self.decoder.decode_targets(target_tokens, target_lengths)
            
            for k, ref in enumerate(refs):
                hypothesis = self.decoder.greedy_decode(log_probabilities[k].cpu(), output_lengths[k].item())
               
                w_err += edit_distance(ref.split(), hypothesis.split())
                w_tot += len(ref.split())
                c_err += edit_distance(ref, hypothesis)
                c_tot += len(ref)
                
                if shown < show:
                    print(f"  REF: {ref}\n  HYP: {hypothesis}\n")
                    shown += 1
        val_loss = total_loss / max(num_batches, 1)
        metrics = {
            "val_loss": val_loss,
            "wer": w_err / max(w_tot, 1),
            "cer": c_err / max(c_tot, 1),
        }
        
        print(f"val_loss: {metrics['val_loss']:.4f} | WER: {metrics['wer']:.2%}| CER: {metrics['cer']:.2%}  | infeasible clips {n_infeasible} | skipped batches {n_skipped}")
        return metrics

    

    def fit(self, t0):

        best_loss = float("inf")
         
        for epoch in range(self.start_epoch + 1, self.epochs + 1):
            stats = self.train_epoch(epoch, t0)
    
            metrics = self.validate()
            val_loss = metrics.get("val_loss")
            
            improved = val_loss < best_loss
            if improved:
                best_loss = val_loss
                self.save(self.ckpt_path, epoch) 
            
            
            self.log.log(epoch=epoch, **stats, **metrics)
            

            self.save(self.last_path, epoch) 

    def save(self, path, epoch):

        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.sched.state_dict(), 
            "epoch": epoch,
            "best_score": self.best_score,
            "vocab": self.vocab,
            "model_config": self.model.model_config,
        }, path)

    def load(self, path, resume=False):

        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        
        if checkpoint["vocab"] != self.vocab:
            raise ValueError("checkpoint vocabulary differs from the current vocab.json")
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        
        if resume:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.sched.load_state_dict(checkpoint["scheduler_state_dict"])
            self.best_score = checkpoint["best_score"]
            self.start_epoch = checkpoint["epoch"]
        
        return checkpoint["epoch"]
    
class MetricLogger:
    def __init__(self, run_dir, filename="metrics.jsonl", config=None):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / filename
        if config is not None:   # write the settings once, next to the metrics
            (self.dir / "config.json").write_text(
                json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")

    def log(self, **metrics):
        metrics["time"] = time.time()
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(metrics, ensure_ascii=False) + "\n")

    
MODELS = {"cnn": CNN, "transformer": StreamingTransformer}

def compute_global_mean_variance(train_loader, save_path, n_mels=N_MELS):
    # Welford algorithm for calculating variance
    count = 0
    mean = torch.zeros(n_mels, dtype=torch.float64)
    M2 = torch.zeros(n_mels, dtype=torch.float64)  # Sum of squared differences
    
    for mel, lens, _, _ in train_loader:
        # mel: (B, T, n_mels), lens: (B,)
        mel = mel.to(torch.float64)
        for i in range(mel.size(0)):
            valid_frames = mel[i, :lens[i]]  # Exclude padding frames
            
            n = valid_frames.size(0)
            if n == 0:
                continue

            batch_mean = valid_frames.mean(dim=0)
            batch_var = valid_frames.var(dim=0, unbiased=False)

            delta = batch_mean - mean # Computes distance between new utterance's average energy and global average.
            total_count = count + n
            mean = mean + delta * (n / total_count) # shifts global mean toward the new utterance's mean
            M2 = M2 + batch_var * n + (delta ** 2) * (count * n / total_count) 
            count = total_count

    std = torch.sqrt(M2 / count).clamp(min=1e-6)  # Avoid division by zero on silent bins
    stats = {
        "mean": mean.to(torch.float32),  # (n_mels,)
        "std": std.to(torch.float32),    # (n_mels,)
    }
    torch.save(stats, save_path)
    return stats

def make_run_name(args, hours=None, tag=None):
    parts = [args.model]
    parts += ["streaming"]
    parts.append(f"overfit{args.overfit}" if args.overfit else f"{hours:g}h")
    parts += [f"lr{args.lr:g}", f"bs{args.bs}", f"ep{args.epochs}", f"device{args.device}"]
    if tag:
        parts.append(tag)                         
    parts.append(datetime.now().strftime("%m%d-%H%M"))
    return "_".join(parts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=16) # batch size
    ap.add_argument("--lr", type=float, default=1e-3) # learning rate
    ap.add_argument("--overfit", type=int, default=0, help="train+eval on N utts")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--resume-path", type=str, default=None)
    args = ap.parse_args()
    
    featurizer = LogMelFeaturizer()
    train_ds = CzechSpeechDS("train", featurizer)
    val_ds   = CzechSpeechDS("validation", featurizer)
    vocab = train_ds.vocab  
    
    hours = sum(r["dur"] for r in train_ds.samples) / 3600
    
    if args.overfit:
        idx = random.Random(0).sample(range(len(train_ds)), args.overfit)
        train_ds = Subset(train_ds, idx)
        val_ds = train_ds
    
    
    train_loader = DataLoader(train_ds, batch_size=args.bs,num_workers=args.workers, shuffle = True, collate_fn=collate_function) 
    
    val_loader   = DataLoader(val_ds, batch_size=args.bs, num_workers=args.workers, shuffle=False,
                          collate_fn=collate_function)

    stats_path = "data/MeanVar.pt"
    compute_global_mean_variance(train_loader, stats_path, n_mels=N_MELS)

    device = args.device
    model = MODELS[args.model](vocab, stats_path)
    
   
    resuming = args.resume_path is not None
    run_name = (Path(args.resume_path).parent.name if resuming
            else args.run_name or make_run_name(args, hours, args.tag))

    trainer = Trainer(model, vocab, args.epochs, args.lr, train_loader, run_name, val_loader,  device = device)
    if args.resume_path is not None:
        done = trainer.load(args.resume_path, True)
        print(f"resumed after epoch {done}")
        
    t0 = time.time()
    trainer.fit(t0) 
    
 

    """ 
    TEST:
    audio_buf = featurizer.init_state()
    cnn_states = model.init_state(batch=1)

    with torch.no_grad():
        for _ in range(5):  # Simulate 5 incoming 80 ms microphone chunks
            shapes = [b.shape for b in cnn_states]
            raw_chunk = torch.randn(1280)
            mel_chunk, audio_buf = featurizer.step(raw_chunk, audio_buf)
            if mel_chunk is not None:
                # Add batch dim: (T_chunk, N_MELS) -> (1, T_chunk, N_MELS)
                log_probs, new_state = model.step(mel_chunk.unsqueeze(0), cnn_states)
                assert [b.shape for b in new_state] == shapes """
                
    """ # equivalence TEST:
    from test_streaming import run_all
    run_all(model) """
        
    
""" def test_feature_equivalence(feat, n_chunks=5, chunk_samples=2560):
    # 1. Create a random 1D waveform whose length is a multiple of chunk_samples
    total_samples = n_chunks * chunk_samples
    wav = torch.randn(total_samples)

    # 2. Offline extraction: expects (1, N) -> returns (T, 80)
    offline_feats = feat.offline(wav.unsqueeze(0))

    # 3. Streaming extraction: feed chunk_samples at a time
    buf = feat.init_state()
    stream_chunks = []
    for chunk in wav.split(chunk_samples):
        frames, buf = feat.step(chunk, buf)
        stream_chunks.append(frames)
    streaming_feats = torch.cat(stream_chunks, dim=0)

    # 4. Verify shapes and numerical equivalence
    assert offline_feats.shape == streaming_feats.shape, (
        f"Shape mismatch: offline {offline_feats.shape} vs streaming {streaming_feats.shape}"
    )
    max_diff = (offline_feats - streaming_feats).abs().max().item()
    assert torch.allclose(offline_feats, streaming_feats, atol=1e-5), (
        f"Feature mismatch! Max diff: {max_diff}"
    )
    print(f"test_feature_equivalence passed! Shape: {offline_feats.shape}, max diff: {max_diff:.2e}")  """   
    

if __name__ == "__main__":
    main()