"""
test_streaming.py -- does streaming inference reproduce the offline forward pass?
test written by Claude AI

Usage (random weights are fine, training is not needed):

    from test_streaming import run_all
    model = CNN(vocab, stats_path)       # your causal model
    run_all(model)

The model must provide:
    model(x, lens)          -> (log_probs (B, T', V), lens')       offline
    model.init_state(batch, device)  -> list of buffers
    model.step(x, state)    -> (log_probs (B, n // 4, V), new_state)
"""
import torch
import torch.nn as nn


@torch.no_grad()
def stream_forward(model, x, chunk_frames, reset_each_chunk=False):
    """Run x (B, T, F) through model.step in chunks; return (B, T', V)."""
    device = x.device
    state = model.init_state(batch=x.size(0), device=device)
    outs = []
    for i in range(0, x.size(1), chunk_frames):
        if reset_each_chunk:  # sabotage: forget all past context
            state = model.init_state(batch=x.size(0), device=device)
        shapes_before = [tuple(b.shape) for b in state]
        y, state = model.step(x[:, i:i + chunk_frames], state)
        shapes_after = [tuple(b.shape) for b in state]
        assert shapes_after == shapes_before, (
            "state changed shape: a buffer was lost or given to the wrong layer\n"
            f"before {shapes_before}\nafter  {shapes_after}")
        outs.append(y)
    return torch.cat(outs, dim=1)


def randomize_batchnorm(model):
    """Random running statistics make the test sensitive to normalisation mistakes
    (with the default mean 0 / var 1, a wrongly shared BatchNorm could hide)."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.running_mean.normal_(0.0, 0.5)
            m.running_var.uniform_(0.5, 2.0)
            m.weight.data.uniform_(0.5, 1.5)
            m.bias.data.normal_(0.0, 0.2)


def _offline(model, x):
    lens = torch.tensor([x.size(1)])
    with torch.no_grad():
        out, out_lens = model(x, lens)
    return out, int(out_lens[0])


def test_model_equivalence(model, n_mels=80, chunk_out_frames=(1, 2, 4, 8),
                           n_out=200, atol=1e-4, seed=0):
    """Offline output == streamed output, for several chunk sizes.

    n_out output frames per run, chosen larger than the receptive field (121 frames)
    so that the buffers are exercised in their steady state, not just at the start.
    """
    torch.manual_seed(seed)
    model.eval()                      # BatchNorm uses running stats, dropout off
    randomize_batchnorm(model)
    device = next(model.parameters()).device

    for m in chunk_out_frames:
        chunk = 4 * m                 # feature frames per chunk: multiple of 4
        T = 4 * n_out                 # multiple of every chunk size used
        assert T % chunk == 0
        x = torch.randn(1, T, n_mels, device=device)

        off, off_len = _offline(model, x)
        st = stream_forward(model, x, chunk)

        assert off.shape == st.shape, f"m={m}: shapes differ {tuple(off.shape)} vs {tuple(st.shape)}"
        assert off_len == st.size(1), f"m={m}: offline length {off_len} vs streamed {st.size(1)}"

        diff = (off - st).abs().amax(dim=(0, 2))          # max error per output frame
        bad = (diff > atol).nonzero().flatten()
        if len(bad):
            first = int(bad[0])
            raise AssertionError(
                f"m={m} (chunk {chunk} frames): {len(bad)}/{len(diff)} frames differ; "
                f"first at output frame {first}, max diff {diff.max():.3e}.\n"
                "Frame 0 -> check the front-end buffers; later frames -> check a block buffer.")
        print(f"m={m:>2}  chunk {chunk:>3} feature frames ({40 * m} ms)  "
              f"max |offline - streamed| = {diff.max():.2e}  OK")


def test_detects_broken_streaming(model, n_mels=80, n_out=200, atol=1e-4, seed=0):
    """Negative control: without carried state the outputs MUST differ.
    If this passes silently the equivalence test above cannot detect anything."""
    torch.manual_seed(seed)
    model.eval()
    randomize_batchnorm(model)
    device = next(model.parameters()).device
    x = torch.randn(1, 4 * n_out, n_mels, device=device)
    off, _ = _offline(model, x)
    st = stream_forward(model, x, chunk_frames=16, reset_each_chunk=True)
    diff = (off - st).abs().max().item()
    assert diff > atol, "the test cannot tell broken streaming from correct streaming"
    print(f"negative control: stateless streaming differs by {diff:.2e} (as it should)")


def run_all(model):
    test_model_equivalence(model)
    test_detects_broken_streaming(model)
    print("all streaming tests passed")
