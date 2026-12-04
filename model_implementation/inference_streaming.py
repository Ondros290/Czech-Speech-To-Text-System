import torch
from train_streaming import MODELS
from model_streaming import Decoder
import argparse
import soundfile as sf
import torchaudio.functional as AF

from data_streaming import TARGET_SR
from data_streaming import LogMelFeaturizer

class Inference_Stream:
    def __init__(self, model, weights_path, featurizer, device, stats_path):
        
        self.device = device
        self.featurizer = featurizer

        # Load model architecture and trained weights
        
        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
        
        vocab = checkpoint["vocab"]
        
        self.model = MODELS[model](vocab, stats_path)
            
        self.decoder = Decoder(vocab)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        
        self.model.to(self.device)
        self.model.eval()
        
    def run_stream(self, wav_path, chunk_out_frames=4):
        
        samples = 640 * chunk_out_frames
        # sr = 16000 -> 640 is 10 ms, mel spect. hop length is 160 samples - produces frame every 10 ms,
        # x4 -> because of downsampling by 4 (4 feature frames collapse into 1 frame)
        wav,sr = sf.read(wav_path, dtype="float32")
                
        if wav.ndim > 1: # stereo -> mono
            wav = wav.mean(axis=1)
            
        wav = torch.from_numpy(wav)
        
        if sr != TARGET_SR:
            wav = AF.resample(wav, orig_freq=sr, new_freq=TARGET_SR)
            
        state = self.model.init_state(device=self.device)
            
        for start in range(0, wav.numel(), samples):
            wav_chunk = wav[start:start+samples]
            if wav_chunk.numel() == 0:
                break
            
            features = self.featurizer(wav_chunk.unsqueeze(0))
            
            features = features.to(self.device)
            
            log_probabilities, state = self.model.step(features, state)
            
            hypothesis = self.decoder.greedy_decode_step(log_probabilities[0].cpu())
            
            if hypothesis:
                print(hypothesis, end="", flush=True)
            

if __name__ == "__main__":
    
    ap = argparse.ArgumentParser(add_help=False)

    #ap.add_argument("--out", default=None, help="output folder (default results/<run>__test)")
    ap.add_argument("--bs", default=16, type=int)
    ap.add_argument("--workers", default=6, type=int)
    ap.add_argument("--model", default="cnn")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--weights_path", type=str, required=True)
    ap.add_argument("--audio_path", type=str, required=True)
    ap.add_argument("--stats_path", type=str, required=True)

    args = ap.parse_args()      
    
    model = args.model
    device = args.device
    weights_path = args.weights_path
    featurizer = LogMelFeaturizer()
    predictor = Inference_Stream(model, weights_path, featurizer, device, args.stats_path) 
    
    predictor.run_stream(args.audio_path)