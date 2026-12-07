import torch
import torch.nn as nn
import torch.nn.functional as F
import random, math, glob, os, sys

SEED = 1337
random.seed(SEED)
torch.manual_seed(SEED)

DATA_DIR = 'data'
BLOCK_SIZE = 64
N_EMBD = 64
N_HEAD = 4
N_LAYER = 2
BATCH_SIZE = 32
LR = 3e-4
STEPS = 2000
EVAL_INTERVAL = 200
EVAL_ITERS = 50
TRAIN_FRAC = 0.9

files = sorted(glob.glob(os.path.join(DATA_DIR, '**', '*.py'), recursive=True))
text = ''
for f in files:
    try:
        with open(f, 'r', encoding='utf-8', errors='ignore') as fh:
            text += fh.read() + '\n'
    except: pass

chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda ids: ''.join(itos[i] for i in ids)

data = torch.tensor(encode(text), dtype=torch.long)
n = int(TRAIN_FRAC * len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([d[i:i + BLOCK_SIZE] for i in ix])
    y = torch.stack([d[i + 1:i + BLOCK_SIZE + 1] for i in ix])
    return x, y

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(N_EMBD, head_size, bias=False)
        self.query = nn.Linear(N_EMBD, head_size, bias=False)
        self.value = nn.Linear(N_EMBD, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))
    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x); q = self.query(x); v = self.value(x)
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        return wei @ v

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(N_EMBD, N_EMBD)
    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.ReLU(), nn.Linear(4 * n_embd, n_embd))
    def forward(self, x): return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, N_EMBD)
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = nn.Sequential(*[Block(N_EMBD, N_HEAD) for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size)
    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -BLOCK_SIZE:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

model = TinyGPT()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

for step in range(STEPS):
    if step % EVAL_INTERVAL == 0 or step == STEPS - 1:
        losses = estimate_loss()
        print(f'step {step}: train {losses["train"]:.4f}, val {losses["val"]:.4f}')
    xb, yb = get_batch('train')
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

losses = estimate_loss()
print(f'final: train {losses["train"]:.4f}, val {losses["val"]:.4f}')

# Experiment 1: Different temperatures
print('\n=== EXPERIMENT 1: Temperature ===')
for temp in [0.3, 0.8, 1.5]:
    prompt = 'def '
    context = torch.tensor([encode(prompt)], dtype=torch.long)
    out_ids = model.generate(context, 200, temperature=temp)[0].tolist()
    print(f'T={temp}: {decode(out_ids)[:120]}...')

# Experiment 2: Different model sizes
print('\n=== EXPERIMENT 2: Model sizes ===')
for n_layer, n_embd in [(1, 32), (2, 64), (4, 128)]:
    # Recreate model with different size
    N_LAYER = n_layer
    N_EMBD = n_embd
    N_HEAD = max(1, n_embd // 16)
    model2 = TinyGPT()
    n_params = sum(p.numel() for p in model2.parameters())
    print(f'Layers={n_layer}, Embd={n_embd}, Params={n_params}')

# Experiment 3: Train on different text (ERP code vs stdlib)
# We already train on stdlib (os.py, argparse.py, collections.py)
# For ERP code, we'd need the ERP repo - skipping for now

# Experiment 4: Train longer - watch for overfitting
print('\n=== EXPERIMENT 4: Longer training (extra 2000 steps) ===')
for step in range(2000):
    if step % 500 == 0:
        losses = estimate_loss()
        print(f'extra step {step}: train {losses["train"]:.4f}, val {losses["val"]:.4f}')
    xb, yb = get_batch('train')
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

losses = estimate_loss()
print(f'final after 4000 steps: train {losses["train"]:.4f}, val {losses["val"]:.4f}')

# Final samples at different temperatures
print('\n=== FINAL SAMPLES ===')
for temp in [0.3, 0.8, 1.5]:
    prompt = 'def '
    context = torch.tensor([encode(prompt)], dtype=torch.long)
    out_ids = model.generate(context, 300, temperature=temp)[0].tolist()
    print(f'\n--- T={temp} ---')
    print(decode(out_ids))