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
        self.left_pad = dilation * (k - 1)   # frames of past context 
        self.conv = nn.Conv1d(c_in, c_out, k, stride=stride, padding=0, dilation=dilation)

    def forward(self, x): # x (B, C, T)
        x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)

    def init_state(self, batch, device):
   
        return torch.zeros(batch, self.c_in, self.left_pad, device=device)

    def step(self, x, buf):
    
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
        self.config = {
            "d": d,
            "k": k,
            "dilations": dilations,
            "p": p,
        }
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
        
        x = self.mean_var(x) 
        
        x, front = self.d_sample.step(x, state[:2]) # DOWNSAMPLING
        x = x.transpose(1,2)
        
        block_bufs = []
        for block, buf in zip(self.blocks, state[2:]):   # each block gets buffer
            x, new_buf = block.step(x, buf)
            block_bufs.append(new_buf)
            
        x = x.transpose(1,2)
        
        return self.fc(x).log_softmax(-1), front+block_bufs
    
def chunk_mask(T, lens, chunk, left_chunks, heads, device):

    # chunk index of every frame: arange(T) // chunk
    position = torch.arange(T, device=device)
    chunk_ids = position // chunk
 
    chunk_i = chunk_ids.unsqueeze(1) # (T, 1)
    chunk_j = chunk_ids.unsqueeze(0) # (1, T)
    
    allowed = (chunk_i - left_chunks <= chunk_j) & (chunk_j <= chunk_i) # matrix of allowed keys that the query can look at
    # past context is limited with left chunks
    
    # mask out padded keys
    valid_frames = position.unsqueeze(0) < lens.to(device).unsqueeze(1) # (B, T) # B - each item's valid length
    allowed = allowed.unsqueeze(0) & valid_frames.unsqueeze(1)
    
    is_pad_query = ~valid_frames.unsqueeze(2)  # (B, T, 1)
    allowed = allowed | is_pad_query  # (B, T, T)
    
    not_allowed = ~allowed
    return not_allowed.repeat_interleave(heads, dim=0)

class StreamingTransformerEncoderLayer(nn.Module):

    def __init__(self, d, heads, ff, p):
        super().__init__()

        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        
        self.attention = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        
        self.linear1 = nn.Linear(d, ff)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(p)
        self.linear2 = nn.Linear(ff, d)

        self.dropout1 = nn.Dropout(p)
        self.dropout2 = nn.Dropout(p)

    def forward(self, x, attn_mask):  # offline / training

        x_norm = self.norm1(x)
        att_out, _ = self.attention(x_norm, x_norm, x_norm, attn_mask=attn_mask, need_weights=False)
        x = x + self.dropout1(att_out)
        
        x_norm2 = self.norm2(x)
        ff1_out = self.linear1(x_norm2)
        
        ff_out = self.linear2(self.dropout(self.activation(ff1_out)))
        
        x = x + self.dropout2(ff_out)
        
        return x
        
    def step(self, x, cache, max_cache):   # streaming: x (B, C, d), cache (B, <=max_cache, d)
 
       
        x_norm = self.norm1(x)
        kv = torch.cat([cache, x_norm], dim=1)
        
        att_out,_ = self.attention(query=x_norm, key=kv, value=kv, need_weights=False)
        
        x = x + self.dropout1(att_out)
        
        x_norm2 = self.norm2(x)
        ff1_out = self.linear1(x_norm2)
        
        ff_out = self.linear2(self.dropout(self.activation(ff1_out)))
        
        x = x + self.dropout2(ff_out)
        
        new_cache = kv[:, max(0, kv.size(1) - max_cache):] # last max cache samples
        
        return x, new_cache

class StreamingTransformer(nn.Module):
    def __init__(self, vocab, stats_path, d=256, heads=4, layers=4, ff=1024, p=0.1,
                 chunk=8, left_chunks=4, max_len=5000):
        super().__init__()
        self.config = {
            "d": d,
            "heads": heads,
            "layers": layers,
            "ff": ff,
            "p": p,
            "chunk":chunk,
            "left_chunks":left_chunks,
            "max_len":max_len,
        }
        self.chunk = chunk
        self.left_chunks = left_chunks
        self.heads = heads
        self.d = d
        self.max_cache = chunk * left_chunks         # frames cached per layer
  
        self.mean_var = GlobalMeanVar(stats_path)
        
        self.d_sample = DownSample(N_MELS, d)
        
        pe = self.create_sinusoidal_encodings(max_len, d).unsqueeze(0) # reshape to (1, max_len, d) for batch broadcasting
        self.register_buffer("pe", pe)
        
        self.encoder_layers = nn.ModuleList([
            StreamingTransformerEncoderLayer(d, heads, ff, p)
            for _ in range(layers)
        ])
        
        self.dropout = nn.Dropout(p = p)
        
        self.norm = nn.LayerNorm(d)
        
        self.fc = nn.Linear(d, len(vocab))
        
    def forward(self, x, lens):                      # x (B, T, 80)
  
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
        ch_mask = chunk_mask(T, lens, self.chunk, self.left_chunks, self.heads, x.device)
    
        for layer in self.encoder_layers:
            x = layer(x, attn_mask=ch_mask)

        x = self.norm(x)
        
        logits = self.fc(x)
        probabilities = logits.log_softmax(-1)
        
        return probabilities, lens

    def init_state(self, batch=1, device="cpu"):

        buffers = []
            
        for conv in [self.d_sample.conv1, self.d_sample.conv2]:
            buffers.append(
                torch.zeros(batch, conv.c_in, conv.left_pad, device=device)
            )
            
        for _ in self.encoder_layers:
            buffers.append(
                torch.zeros(batch, 0, self.d, device=device)
            )
            
        offset = 0
        buffers.append(offset)
     
        return buffers

    @torch.no_grad()
    def step(self, x, state): # x (B, 4 * chunk, 80): exactly one chunk

        x = self.mean_var(x)
                            
        x, front = self.d_sample.step(x, state[:2])
        
        x = x * math.sqrt(x.size(-1)) # scaling
        # positional encoding for the first T' positions
        #  + dropout
        B, T, _ = x.shape
        offset = state[-1]
        x = x + self.pe[:, offset:offset+T, :]
        
        #assert x.size(1) == 4 * self.chunk
        assert offset + T <= self.pe.size(1)
        
        x = self.dropout(x)
        
        # padding mask (B, T')
        # all sequences in a batch must be padded to the longest sequence length
                
        layer_bufs = []
        for layer, buf in zip(self.encoder_layers, state[2:-1]):   # each block gets buffer
            x, new_buf = layer.step(x, buf, self.max_cache)
            layer_bufs.append(new_buf)

        x = self.norm(x)
        
        logits = self.fc(x)
        probabilities = logits.log_softmax(-1)
        
        new_state = list(front) + layer_bufs + [offset + T]
        
        return probabilities, new_state
            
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
        
    def reset(self):
        self.prev = None
    
    def greedy_decode_step(self, log_probs):  # (T, C)
        ids = log_probs.argmax(-1).tolist() # ids of the highest probabilities
        out = []

        for i in ids:
            if i != self.prev and i != self.blank_id:  # collapse repeats, then drop blanks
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
    
    

