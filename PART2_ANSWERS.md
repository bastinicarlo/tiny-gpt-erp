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

**Query, Key, Value — character-level example:**

In the character stream `total = 1 + 2`, the closing `)` (if present) or the `2` looks back for its matching opening token. A simpler character-level case: in `return total`, the `t` in `total` looks back to the `t` in `return` — same character, same vector. Or: the `=` looks back for the variable name on its left.

When the model processes a character as **query**, it asks "what earlier character is relevant?" The **key** of each earlier character answers "what do I offer?" The dot product scores the match. The **value** of the best match gets mixed in.

**Why only look back?**
The **causal mask** (lower-triangular) zeros out future positions before softmax. During training the target is the *next* character; seeing it would let the model cheat. At generation this ensures left-to-right autoregressive decoding.

---

### 4. The Block

**Attention vs. feed-forward:**

- **Attention** (the "meeting"): tokens exchange information — each gathers context from others via weighted value mixing. Computes relations between tokens.
- **Feed-forward** (independent per token): a two-layer MLP (expand → ReLU → project back) that transforms each token's vector independently. Our script uses ReLU.

**Residual connection:**
`x = x + sublayer(norm(x))` — adds the input back. Creates a gradient highway so deep stacks stay trainable. Pre-LN stabilizes activation scale.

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

**Loss:** cross-entropy = `-ln p(true_next_char)`. Measures surprise.
- `p = 1` → 0
- `p = 0.5` → 0.69
- `p = 0.24` (lecture's run after 2000 steps) → 1.44
- Blind guess among 99 chars (`p = 1/99`) → ln(99) ≈ 4.60

Training minimizes this: push probability of true next char up.

**Validation split (90/10):**
- Both losses fall → learns generalizable patterns.
- Train falls, val rises → memorizes (overfits).
The split lets us detect this.

---

### 7. Scale

**Our model vs. GPT-3 (base):**

| | Our Mini Model | GPT-3 (base) |
|--|----------------|--------------|
| Parameters | ~115k | 175B |
| Training text | ~200 KB | ~300B tokens |
| Compute | Laptop CPU, minutes | Thousands of GPUs, weeks |
| Capability | Continues text, looks like Python | Continues text |

**Why no questions?** Both only do next-token prediction. Answering questions needs extra instruction tuning + human feedback (RLHF) — the chat model, not the base model. Our model models `P(next_char | context)`, not `P(answer | question)`.

---

## Short Exercises (Calculator)

### 1. Tokens in `return x` (character tokenizer)

`return x` = 8 characters: `r`, `e`, `t`, `u`, `r`, `n`, ` `, `x` → **8 tokens**.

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
