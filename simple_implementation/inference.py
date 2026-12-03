import torch
import argparse
import soundfile as sf
import torchaudio.functional as AF
from model import CNN, Transformer, Decoder
from train import MODELS
from data import LogMelFeaturizer, load_vocab, TARGET_SR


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
    
if __name__ == "__main__":
    
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--weights_path", type=str)
    ap.add_argument("--audio_path", type=str)
    args = ap.parse_args()
    
    model = args.model
    
    
    device = args.device
    weights_path = args.weights_path
    featurizer = LogMelFeaturizer()
    
    
    

    predictor = Inference(model, weights_path, featurizer, device)


    text = predictor.transcribe(args.audio_path)
    print("Transcription:", text)