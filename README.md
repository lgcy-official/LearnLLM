All major components are implemented in `model.py`:

- `Head`: single self-attention head with causal masking
- `MultiHeadAttention`: parallel attention heads with output projection
- `FeedForward`: MLP block
- `Block`: Transformer block (attention + MLP with residuals)
- `BigGPT`: embedding layers + stacked blocks + output head

## Hyperparameters (Default)
Defined near the top of `model.py`:
- `batch_size = 64`
- `block_size = 64`
- `n_embd = 128`
- `n_head = 4`
- `n_layer = 4`
- `max_iters = 5000`
- `learning_rate = 3e-4`

These are set for a fast, small model that trains on CPU or GPU.

## Running It
1. Install dependencies:
   - `torch`
2. Run training:
```bash
python model.py
```

The script will:
- Train the model
- Print periodic loss
- Generate ~500 characters of sample text
- Save weights to `mini_gpt_model.pth`

## Results
After training, the script prints a short generated sample. Expect output that mimics the structure and vocabulary of `input.txt` with occasional nonsense or grammatical drift, since this is a small character-level model trained on limited data.

## Customize
You can easily adapt this:
- Swap `input.txt` with your own dataset
- Increase `block_size`, `n_layer`, `n_head`, or `n_embd`
- Train longer by increasing `max_iters`

## Notes
This is a learning-focused implementation: simple, readable, and hackable. It’s not optimized for large-scale training or production use.

## License
Choose a license (MIT, Apache-2.0, etc.) and add it here.
