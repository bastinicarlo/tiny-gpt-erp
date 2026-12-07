# tiny_gpt.py — a mini character-level language model

A small transformer language model you can train on a laptop CPU in a few minutes.
It follows the architecture from Session 9 ("How an LLM Works Inside") and the
exercise "Finish the ERP, Look Inside an LLM" (Part 3).

## What it does

1. Reads every `.py` file in a folder (default `data/`) and concatenates them into one
   long text.
2. Builds a **character tokenizer**: every distinct character becomes a number.
3. Splits the encoded text into 90 % training / 10 % validation.
4. Trains a small transformer (embeddings + positions, causal attention, feed-forward
   blocks, output head) to predict the next character.
5. Prints training and validation loss at regular intervals.
6. Generates text from a prompt (`"def "`) with an adjustable temperature.

## Run it

```bash
python tiny_gpt.py data
```

Optional: change settings by editing the constants at the top of the file
(`BLOCK_SIZE`, `N_EMBD`, `N_HEAD`, `N_LAYER`, `STEPS`, `TEMPERATURE`, …).

## Architecture (file → next token)

```
text  ->  CharTokenizer  ->  token ids
ids   ->  token embedding + position embedding  ->  vectors
vectors ->  N x Block (attention + feed-forward, residual + layer norm)
        ->  final layer norm  ->  output head  ->  logits (one score per char)
logits ->  softmax  ->  probabilities  ->  sample (with temperature)
```

### Components

- **CharTokenizer** (`stoi`/`itos`, `encode`/`decode`): maps each character to its
  index in the sorted vocabulary. The same character always gets the same number.
- **get_batch**: picks random windows of `BLOCK_SIZE` characters; the target `y` is
  the same window shifted by one character (predict the next char).
- **Head**: one attention head. Computes query/key/value projections, the dot-product
  scores, applies the causal mask (a token may only look back), softmax, then mixes
  the values.
- **MultiHeadAttention**: runs several heads in parallel and projects their
  concatenated output back to `N_EMBD`.
- **FeedForward**: a small two-layer MLP applied independently to each token's vector.
- **Block**: `x = x + attention(norm(x))`, then `x = x + feedforward(norm(x))`
  (residual connections + layer norm).
- **TinyGPT**: token embedding + position embedding → N blocks → final layer norm →
  linear output head producing one logit per vocabulary character. Loss is
  cross-entropy between logits and targets.
- **generate**: repeatedly takes the last `BLOCK_SIZE` tokens, runs the model, divides
  the last logits by `temperature`, softmax, samples one token, appends it.

## Key ideas from the slides

- **Tokens**: the model only sees numbers. Character tokenization keeps the tokenizer
  to a few lines; the cost is longer sequences and the model must learn spelling.
- **Embeddings**: a token number is not "more" than another, so it picks a learned
  vector row. A position vector is added so word order matters.
- **Attention**: query (what am I looking for?), key (what do I offer?), value (what do
  I pass on?). The causal mask ensures a token never sees future tokens.
- **Block**: attention lets tokens exchange information; feed-forward processes each
  token alone. Residuals keep deep stacks trainable.
- **Output**: logits → softmax → probabilities; temperature scales the logits before
  softmax (low = confident, high = diverse).
- **Training**: loss = `-ln p(true next token)` (cross-entropy). 90/10 split detects
  memorisation (train loss down, val loss up).
- **Scale**: same building blocks as GPT-3; our tiny model only continues text, it
  cannot answer questions.

## Experiments (run at least two)

1. Temperature: generate with 0.3, 0.8, 1.5 and compare samples.
2. Change `N_LAYER` or `N_EMBD` and watch loss/params change.
3. Train on different text (ERP code vs. stdlib).
4. Train much longer and check whether val loss stops falling while train loss keeps
   dropping.

## Record (for the deliverable)

- Settings used (blocks, vector size, context length, steps) and number of parameters.
- Loss at start / middle / end for train and validation.
- One sample at the start and one at the end.
- Observations from experiments and one surprising thing.

## Reproducibility

`SEED = 1337` is set for `random` and `torch`, so a run can be repeated. The model
has ~115k parameters with the default settings and trains in ~2 minutes on CPU.

## Experiment Results (Part 3)

See `EXERCISE_SOLUTIONS.md` for full details. Summary:

| Experiment | Finding |
|------------|---------|
| Temperature 0.3 / 0.8 / 1.5 | 0.3 = repetitive loops; 0.8 = balanced Python-like; 1.5 = chaotic |
| Model size (1L/32D, 2L/64D, 4L/128D) | 20k / 116k / 824k params; base is CPU sweet spot |
| Longer training (4000 steps) | Both losses fall but gap widens (0.47→0.60) → early overfitting |
| Different text (stdlib vs ERP) | Stdlib → learns `def`, `class`, indentation; ERP would learn domain terms |

Final loss after 4000 steps: **train 1.35, val 1.95** (from 4.66 start).
