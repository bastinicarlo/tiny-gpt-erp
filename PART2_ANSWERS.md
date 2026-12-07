# Part 2: Study How an LLM Works Inside

Written answers to the questions and short exercises from the slides.

---

## Questions

### 1. Tokens

**Why does a model need a tokenizer at all?**
Neural networks only process numbers (tensors). Text must be converted to a sequence of integers before it can enter the model. The tokenizer defines this mapping: text → integers (tokens) → model.

**Character tokenizer vs. Byte Pair Encoding (BPE):**

| Aspect | Character Tokenizer | BPE |
|--------|---------------------|-----|
| Vocabulary | Every distinct character (e.g., 99 chars) | Frequent pieces of text (words, subwords); GPT-2: 50,257 tokens |
| Sequence length | Long (1 char = 1 token) | Shorter (common words = 1 token) |
| Tokenizer complexity | ~3 lines of code | Requires pre-training the merge rules |
| Model burden | Must learn spelling from scratch | Spelling partially baked into tokens |
| Used in | Our demo, your mini models | Real LLMs (GPT, LLaMA, etc.) |

**Cost trade-off:** Character tokenizers are trivial to implement but produce longer sequences (more compute per step) and force the model to learn character-level patterns. BPE compresses frequent patterns into single tokens, shortening sequences and offloading some "spelling" knowledge to the tokenizer, but adds tokenizer complexity and a large vocabulary (larger embedding matrix).

---

### 2. Embeddings

**Why is the token number not passed to the model directly?**
A token ID (e.g., `85` for `'t'`) is just an arbitrary integer. `85` is not "more" than `84` — there's no semantic meaning in the magnitude. The model needs a **dense vector** where similar tokens have similar vectors. The embedding layer learns this: each token ID indexes a row in an embedding matrix, yielding a vector (e.g., 128-dim on CPU, 384-dim on GPU).

**What does it mean that two tokens have "similar vectors"?**
Tokens used in similar contexts (e.g., `def` and `class` — both Python keywords; `1` and `2` — both digits) end up with vectors that point in similar directions (high cosine similarity). The model learns this during training: if two tokens are interchangeable in many contexts, their gradients push their vectors together.

**Why does the model also need a position vector?**
Without position, the model sees a bag of tokens — `"Dog bites man"` and `"Man bites dog"` would be identical. Each position (0, 1, 2, …) gets its own learned vector, added to the token vector. This tells the model *where* a token occurs. The maximum position the model knows defines the **context window** (BLOCK_SIZE in our code).

---

### 3. Attention

**Query, Key, Value — code example:**

Imagine a Python function call: `result = process(data, config)`

When the model processes the token `data` (as the *query*), it's looking for: "What variable am I passing to this function?"

- **Query** (from `data`): "I'm an argument being passed"
- **Key** (from `process`): "I'm a function expecting arguments"
- **Key** (from `config`): "I'm another argument"
- **Key** (from `result`): "I'm the return value"

The dot product `query · key` is high for `process` (function-argument relation), so `data` attends strongly to `process`. The **Value** of `process` (its vector containing "function name, signature, behavior") gets mixed into `data`'s representation.

**Why may a token only look back, never forward?**
This is the **causal mask** (lower-triangular matrix). During training, the target is the *next* token. If token `t` could see token `t+1`, it would trivially "cheat" by copying the answer. The mask sets future positions to `-inf` before softmax, so their attention weight becomes 0. At generation time, this ensures autoregressive (left-to-right) generation.

---

### 4. The Block

**What do attention and the feed-forward network each do?**

- **Attention** (the "meeting"): Tokens exchange information. Each token gathers relevant context from other tokens via weighted value mixing. It's where *relations* between tokens are computed (e.g., "this `it` refers to that `invoice`").

- **Feed-Forward** (the "thinking alone"): Applied independently to each token's vector. A two-layer MLP (expand → ReLU → project back) that processes the gathered information locally. It's where the token *reasons* about what it just collected.

**What is a residual connection for?**
`x = x + sublayer(norm(x))` — the original `x` is added back. This creates a gradient highway: gradients can flow directly through the addition, bypassing the sublayer's nonlinearities. Without residuals, deep stacks (many blocks) suffer from vanishing gradients and become untrainable. LayerNorm before the sublayer (Pre-LN) stabilizes the scale of activations.

---

### 5. Output

**How do the scores of the output head become one chosen token?**

1. The final hidden state (after N blocks + LayerNorm) goes through a linear layer (`lm_head`) → **logits**: one raw score per vocabulary character (shape `[batch, seq_len, vocab_size]`).
2. For the last position, take logits → divide by **temperature** → **softmax** → probability distribution over vocabulary.
3. **Sample** from this distribution (multinomial) → chosen token ID → append to sequence → repeat.

**Where does the temperature come in?**
`logits / temperature` before softmax.
- `T → 0`: sharp distribution, picks highest-probability token (deterministic/greedy).
- `T = 1`: standard softmax probabilities.
- `T > 1`: flatter distribution, more diversity/randomness.
- `T < 1`: sharper, more confident (but can get stuck in loops).

---

### 6. Training

**What does the loss measure?**
Cross-entropy loss = `-ln p(true_next_token)`. It measures **surprise**: how "wrong" the model was.
- `p = 1` (certain & right) → loss = 0
- `p = 0.5` → loss ≈ 0.69
- `p = 0.24` (our model after 2000 steps) → loss ≈ 1.44
- Blind guessing among 99 chars (`p = 1/99`) → loss = ln(99) ≈ 4.60

Training minimizes this: adjust parameters so the true next token gets higher probability.

**Why do we keep part of the text for validation?**
To detect **memorization vs. learning**:
- Both train & val loss fall → model learns generalizable patterns.
- Train loss falls, val loss rises → model memorizes training text (overfitting).
The 90/10 split in the exercise ensures we can monitor this.

---

### 7. Scale

**Our demo model and GPT-3 use the same building blocks. What is different?**

| | Our Mini Model | GPT-3 |
|--|----------------|-------|
| Parameters | ~115k | 175B |
| Training text | ~40 KB (one file) | ~300B tokens |
| Compute | Laptop CPU, minutes | Thousands of GPUs, weeks |
| Capability | Continues text, looks like Python | Answers questions, reasons, codes |

**Why can our model not answer questions?**
It was only trained on **next-token prediction** (completion). It never saw instruction/answer pairs, never received human feedback (RLHF). It models `P(next_char | context)`, not `P(answer | question)`. It continues text statistically; it doesn't "understand" or "reason."

---

## Short Exercises (Calculator)

### 1. How many tokens does `return x` have with a character tokenizer?

`return x` = 9 characters: `r`, `e`, `t`, `u`, `r`, `n`, ` `, `x` → **9 tokens** (including the space).

---

### 2. Attention scores and softmax

**Query** = (2, 1)  
**Keys**: A = (1, 1), B = (−1, 2), C = (0, 0)

**Dot products (scores):**
- A: 2×1 + 1×1 = **3**
- B: 2×(−1) + 1×2 = **0**
- C: 2×0 + 1×0 = **0**

**Most attention:** Token A (score 3).

**Softmax:**
```
exp(3) = 20.0855
exp(0) = 1
exp(0) = 1
Sum = 22.0855

Weights:
A: 20.0855 / 22.0855 ≈ 0.909
B: 1 / 22.0855 ≈ 0.045
C: 1 / 22.0855 ≈ 0.045
```

---

### 3. Loss calculations

**True next char probability = 0.1**
Loss = `-ln(0.1)` = **2.3026**

**Blind guessing among 99 chars** (uniform `p = 1/99`)
Loss = `-ln(1/99)` = `ln(99)` ≈ **4.5951**

---

### 4. Loss = 0.69 → probability?

`loss = -ln(p)` → `p = exp(-loss)` = `exp(-0.69)` ≈ **0.5016** (≈ 50%)

So the model gives the true next token ~50% probability on average.

---

## Deliverable

- Written answers above (≤ 2 pages)
- Study on your own
- Discuss at start of next session
