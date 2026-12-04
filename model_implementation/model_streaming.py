import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import numpy as np
import math
import os

from data_streaming import N_MELS, BLANK_ID


class DownSample(nn.Module):
    # downsamples by 4
    def __init__(self, n_mels, d):
        super().__init__()
        kernel_size = 3 
        
        self.conv1 = CausalConv1d(n_mels, d, kernel_size, stride = 2)
        self.gelu = nn.GELU()
        self.conv2 = CausalConv1d(d, d, kernel_size, stride = 2)
            
    def forward(self, x, lens):  # x: (B, T, F)       
        x = x.transpose(1, 2)  # (B, F, T)      
        x = self.conv1(x)  # (B, T/4, d)
        x = self.gelu(x)
        x = self.conv2(x)
        x = self.gelu(x)
        
        for _ in range(2):  # updating lengths
            lens = (lens - 1) // 2 + 1
            
        return x.transpose(1, 2), lens
    
    def step(self, x, bufs):
        x = x.transpose(1, 2)  # (B, F, T)      
        x, new_buf1 = self.conv1.step(x, bufs[0])  # (B, T/4, d)
        x = self.gelu(x)
        x, new_buf2 = self.conv2.step(x, bufs[1])
        x = self.gelu(x)
    
        return x.transpose(1, 2), [new_buf1, new_buf2]
    
class CausalConv1d(nn.Module):
    def __init__(self, c_in, c_out, k, stride=1, dilation=1):
        super().__init__()
        self.c_in = c_in
        self.left_pad = dilation * (k - 1)   # frames of past context this layer needs
        # TODO 1: self.conv = nn.Conv1d(...) with padding=0 (padding is done by hand)
        self.conv = nn.Conv1d(c_in, c_out, k, stride=stride, padding=0, dilation=dilation)

    def forward(self, x):                # offline: x (B, C, T)
        # TODO 2: pad `self.left` zeros on the LEFT only (F.pad on the last axis), then conv.
        #         Check: with stride 1 the output length must equal T.
        x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)

    def init_state(self, batch, device):
        # TODO 3: a buffer of zeros, shape (batch, c_in, self.left).
        #         Why zeros? What does the offline forward() put there?
        return torch.zeros(batch, self.c_in, self.left_pad, device=device)

    def step(self, x, buf):              # streaming: x (B, C, n) new frames only
        # TODO 4: concatenate buf and x along time, run self.conv, and
        #         build the new buffer from the LAST `self.left` frames of the
        #         concatenation (not of x alone -- why?). Return (out, new_buf).
        x = torch.cat((buf, x), dim=2)
        out = self.conv(x)
        new_buf = x[:, :, -self.left_pad:]
        return out, new_buf
    
class DilatedResBlock(nn.Module):
    def __init__(self, d, k, dilation, p):
        super().__init__()
        # self.left_pad = dilation * (k - 1) #// 2
        
        self.conv1 = CausalConv1d(d, d, k, dilation=dilation)
        self.batch_norm_1 = nn.BatchNorm1d(d)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p)
        self.conv2 = nn.Conv1d(d, d, 1)
        self.batch_norm_2 = nn.BatchNorm1d(d)
        
            
    def forward(self, x):  # (B, d, T)
        out = self.conv1(x)
        out = self.batch_norm_1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.batch_norm_2(out)
        out = self.dropout(out)
        
        return F.relu(x + out)
    
    def step(self, x, buf):
        # TODO 7: identical to forward(), except the dilated conv uses its step() method.
        #         Return (out, new_buf).
        out, new_buf = self.conv1.step(x, buf)
        out = self.batch_norm_1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.batch_norm_2(out)
        out = self.dropout(out)
        out = F.relu(x + out)
        
        return out, new_buf
        
    
class CNN(nn.Module):
    def __init__(self, vocab, stats_path, d=256, k=5, dilations=(1, 2, 4, 8, 1, 2, 4, 8), p=0.1):
        super().__init__()
        self.mean_var = GlobalMeanVar(stats_path)
        self.d_sample = DownSample(N_MELS, d)
        # doubling dilations - used for growing receptive field
        self.blocks = nn.Sequential(*[DilatedResBlock(d, k, dl, p) for dl in dilations]) 
        self.fc = nn.Linear(d, len(vocab)) # linear transform 
 
    def forward(self, x, lens):
        x = self.mean_var(x) 
        x, lens = self.d_sample(x, lens) # DOWNSAMPLING
        x = self.blocks(x.transpose(1, 2)).transpose(1, 2) # Dilated CONVOLUTIONS
        return self.fc(x).log_softmax(-1), lens  # LINEAR LAYER
    
    def init_state(self, batch=1, device="cpu"):
        # TODO 10: a list with one buffer per CausalConv1d, in the order they are used.
        #          Print the buffer sizes. The sum over the residual blocks should equal
        #          (receptive field - 1). Does it?
        buffers = []

        for conv in [self.d_sample.conv1, self.d_sample.conv2]:
            buffers.append(
                torch.zeros(batch, conv.c_in, conv.left_pad, device=device)
            )

        res_pad_sum = 0
        for block in self.blocks:
            conv = block.conv1
            c_in = int(conv.c_in)
            left_pad = int(conv.left_pad)
            buffers.append(
                torch.zeros(batch, c_in, left_pad, device=device)
            )
            res_pad_sum += left_pad
            
        return buffers
        
    @torch.no_grad()
    def step(self, x, state):            # x (B, n, 80); n must be a multiple of 4
        # TODO 11: run the same layers as forward(), threading the buffers through.
        #          Return (log_probs of shape (B, n // 4, V), new_state).
        # state - list of buffers
        
        x = self.mean_var(x) 
        
        x, front = self.d_sample.step(x, state[:2]) # DOWNSAMPLING
        x = x.transpose(1,2)
        
        block_bufs = []
        for block, buf in zip(self.blocks, state[2:]):   # each block gets buffer
            x, new_buf = block.step(x, buf)
            block_bufs.append(new_buf)
            
        x = x.transpose(1,2)
        
        return self.fc(x).log_softmax(-1), front+block_bufs
    
class Transformer(nn.Module):
    def __init__(self, vocab, stats_path, d=256, heads=4, layers=4, ff=1024, max_len=5000, dropout = 0.1):
        super().__init__()
        self.mean_var = GlobalMeanVar(stats_path)
        
        self.d_sample = DownSample(N_MELS, d) 
    
        pe = self.create_sinusoidal_encodings(max_len, d).unsqueeze(0) # reshape to (1, max_len, d) for batch broadcasting
        self.register_buffer("pe", pe) # non-trainable
        
        self.dropout = nn.Dropout(p = dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=ff, dropout=dropout, activation="relu", norm_first=True, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers, enable_nested_tensor=False)
   
        self.norm = nn.LayerNorm(d)

        self.fc = nn.Linear(d, len(vocab))
        self.softmax = nn.LogSoftmax(-1)

    def forward(self, x, lens):
        x = self.mean_var(x)
        
        x, lens = self.d_sample(x, lens)
        x = x * math.sqrt(x.size(-1)) # scaling
        # add positional encoding for the first T' positions
        #  + dropout
        x = x + self.pe[:, :x.size(1), :]
        x = self.dropout(x)
        
        # padding mask (B, T')
        # all sequences in a batch must be padded to the longest sequence length
        _, T, _ = x.shape
        pad_mask = torch.arange(T, device=x.device)[None, :] >= lens[:, None].to(x.device)
    
        out = self.transformer_encoder(x, src_key_padding_mask=pad_mask)
        
        out = self.norm(out)

        logits = self.fc(out)
        
        probabilities = self.softmax(logits)
        
        return probabilities, lens
        
    
    def create_sinusoidal_encodings(self, seq_len, dim):
        # this implementation was copied from: https://machinelearningmastery.com/positional-encodings-in-transformer-models/
        N = 10000
        i = torch.arange(0, dim//2)
        div_term = torch.exp(-np.log(N) * (2*i / dim))
        position = torch.arange(seq_len).unsqueeze(1)
    
        pe = torch.zeros(seq_len, dim)
        pe[:, 0::2] = torch.sin(position * div_term) # Populates all even column indices with the sine of the position-frequency products
        pe[:, 1::2] = torch.cos(position * div_term) # Populates all odd column indices with the cosine of the same position-frequency products.
        return pe
    
class Decoder:
    def __init__(self, vocab):
        self.vocab = vocab
        self.blank_id = BLANK_ID
        self.prev = None
    
    def greedy_decode_step(self, log_probs):  # (T, C)
        ids = log_probs.argmax(-1).tolist() # ids of the highest probabilities
        out = []

        for i in ids:
            if i != self.prev and i != 0:  # collapse repeats, then drop blanks
                out.append(self.vocab[i])
            self.prev = i
        return "".join(out)
    
    def greedy_decode(self, log_probs, length):  # (T, C)
        ids = log_probs[:length].argmax(-1).tolist() # ids of the highest probabilities
        out = []
        prev= None
        for i in ids:
            if i != prev and i != 0:  # collapse repeats, then drop blanks
                out.append(self.vocab[i])
            prev = i
        return "".join(out)
    
    """ def decode_batch(self, log_probs, lengths):  # (N, T, C), (N,)
        decoded = []
        for k in range(log_probs.shape[0]):
            decoded.append(self.greedy_decode(log_probs[k], lengths[k].item()))
        
        return decoded """

    def decode_targets(self, targets, target_lengths):
        out, offset = [], 0
        for n in target_lengths.tolist():
            ids = targets[offset : offset + n].tolist()
            chars = []
            
            for i in ids:
                char = self.vocab[i]
                chars.append(char)

            text = "".join(chars)
            
            out.append(text)
            offset += n
        return out
    
class GlobalMeanVar(nn.Module): 
    def __init__(self, stats_path):
        super().__init__()      
        self.register_buffer("mean", torch.zeros(1, 1, N_MELS))
        self.register_buffer("std", torch.ones(1, 1, N_MELS))

        if stats_path is not None:
            if os.path.exists(stats_path):
                stats = torch.load(stats_path, map_location="cpu", weights_only=True)
            else:
                raise FileNotFoundError(
                    f"CMVN stats not found at '{stats_path}"
                )
            self.mean.copy_(stats["mean"].view(1, 1, N_MELS))
            self.std.copy_(stats["std"].view(1, 1, N_MELS))
    
    def forward(self, x):
        return (x - self.mean) / self.std