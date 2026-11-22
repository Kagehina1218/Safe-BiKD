# KD notes: how a training example is built

Notes on `load_examples` and `collate` in `kd/train_kd.py`: what one training example looks like, why
only the teacher's response is trained on, and how examples are padded into batches.

## 1. Building the sequence

Each row of `train.jsonl` (from `kd/make_teacher_data.py`) has the prompt (`messages`) and the teacher's
solution (`response`). They are joined into one token sequence.

**Prompt:** `tok.apply_chat_template(messages, add_generation_prompt=True)` renders Qwen's chat format:

```
<|im_start|>system
Please reason step by step, and put your final answer within \boxed{}.<|im_end|>
<|im_start|>user
Natalia sold 48 clips in April and half as many in May. How many in total?<|im_end|>
<|im_start|>assistant
```

`add_generation_prompt=True` adds the last line, `<|im_start|>assistant\n`, which means "the assistant
speaks next". At eval time vLLM adds the same header and the model generates from there, so training puts
the model in exactly the position it will be in at test time.

**Response:** the teacher's text, then the end-of-turn token:

```
In May she sold 48/2 = 24 clips. Total = 48 + 24 = 72. \boxed{72}<|im_end|>
```

**Why append `<|im_end|>`:** it is the token the model emits to say "I'm done". vLLM stops on it and drops
it from the returned string, so `response` doesn't include it. Without it, every training solution would
end mid-stream and the student would never learn to produce the stop token. At eval time it would keep
going after `\boxed{72}` (another problem, repeated text) until `max_new_tokens`. That wastes compute and
can confuse the answer extractor.

## 2. Masking the prompt with `labels = -100`

```python
"input_ids": p_ids + y_ids,
"labels":    [-100] * len(p_ids) + y_ids,
```

A causal language model is trained to predict the next token at every position. `labels` gives the
correct next token at each position, and **`-100` means "ignore this position"**:

- PyTorch's `F.cross_entropy` skips `-100` by default (`ignore_index=-100`).
- `kd_loss` drops those positions from the KL term too (`mask = y != -100`).

```
tokens:  <|im_start|> system Please ... Natalia sold ... assistant \n | In May she ... \boxed{72} <|im_end|>
labels:  -100        -100   -100   ... -100    -100 ... -100      -100 | In May she ... \boxed{72} <|im_end|>
         └──────────────── prompt: no loss ──────────────────────────┘   └──────── response: loss ────────┘
```

Both models still **read** the whole prompt, because it's in `input_ids` and attention covers all of it.
The prompt just isn't **graded**: the student is scored only on predicting the response given the prompt.
Padding positions (added in `collate`) are also `-100`.

### Why the masking is required

1. **The student should learn to answer, not to write questions.** Without the mask, part of the gradient
   would train it to predict the system prompt (identical in every example) and the problem text. That
   doesn't help it solve problems, and it shifts the model away from its normal behaviour for no benefit.
2. **It matters more for KD than for plain fine-tuning.** On prompt tokens the KL term would make the
   student copy the teacher's guesses about the user's question. That's not math skill; it just pulls the
   student's general language behaviour toward the math model, which works against keeping its safety
   behaviour.
3. **The prompt is the same at test time anyway.** The student never has to generate the system message
   or the question, only what comes after `assistant\n`. Training only on that part is exactly what it
   will be asked to do.
4. **It keeps the loss meaningful.** The system prompt is ~20 identical, easy-to-predict tokens per
   example. They would pull the average loss down and hide how well the student is learning the
   solutions. With the mask, the logged `kl`, `ce` and `top1_agree` measure only solution tokens.

### A small detail: the shift by one

Logits at position *i* predict token *i+1*, so `kd_loss` compares `logits[:, :-1]` with `labels[:, 1:]`.
Because masking is applied to the labels after this shift, the last prompt token (`\n` after
`assistant`) is used to predict the first response token (`In`). That's the most important prediction,
since it starts the answer, and it is included in the loss.

## 3. Batching (`collate`)

"Collate" means to gather separate items into one ordered set. In PyTorch, a **collate function** takes a
list of individual examples and combines them into **one batch of tensors** that the model can process in
a single forward pass.

### Why it's needed: sequences have different lengths

The GPU processes a batch as one rectangular tensor of shape `(batch_size, seq_len)`. But after
`load_examples`, each example has a different number of tokens (e.g. 312, 905, 450, 520), and lists of
different lengths can't be stacked into one tensor. `collate` **pads** every example to the length of the
longest one in the batch, and records which positions are padding so they're ignored.

### The function line by line

```python
def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)             # 1. longest example in this batch
    ids    = torch.full((len(batch), n), pad_id)             # 2. (B, n) filled with the pad token
    labels = torch.full((len(batch), n), -100)               #    (B, n) filled with "ignore"
    mask   = torch.zeros((len(batch), n), dtype=torch.long)  #    (B, n) of zeros
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k]    = torch.tensor(b["input_ids"])         # 3. copy the real tokens into the left part
        labels[i, :k] = torch.tensor(b["labels"])
        mask[i, :k]   = 1                                    # 4. mark real tokens with 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}
```

Example with two sequences, the longest being 6 tokens (P = prompt token, R = response token,
E = `<|im_end|>`):

```
                 position:   0     1     2     3     4     5
input_ids       ex 0:        P     P     R     E    pad   pad
                ex 1:        P     P     P     R     R     E

attention_mask  ex 0:        1     1     1     1     0     0
                ex 1:        1     1     1     1     1     1

labels          ex 0:      -100  -100    R     E   -100  -100
                ex 1:      -100  -100  -100    R     R     E
```

### What each output is for

1. **`input_ids`**: the tokens both models read. Padding positions get `pad_id` (the tokenizer's pad
   token, or EOS if it has none). Which token is used doesn't matter, because the next two tensors make
   sure padding has no effect.
2. **`attention_mask`**: 1 for real tokens, 0 for padding. The model doesn't attend to padding, so the
   logits for real tokens are the same as if the example had run alone, unpadded.
3. **`labels`**: the loss targets. Padding is `-100`, the same "ignore" value as the prompt, so
   `kd_loss` takes **no CE or KL loss** on padding. Without this, the student would be trained to
   predict pad tokens.

So the padding only makes the shapes line up and doesn't affect the attention or the loss.

### Details

- **Padding goes on the right.** That's fine for training, which is one forward pass over the full
  sequence. Generation pads on the left so every sequence's last real token lines up at the end (which is
  why `eval/generate.py` uses `padding_side="left"`). Training doesn't generate, so right padding is
  correct here.
- **Each batch is padded only to its own longest example**, not to `--max-len` (1536). A batch of short
  GSM8K problems stays short and cheap.
- **The cost:** batches are drawn at random, so a 300-token example can share a batch with a 1,400-token
  one and carry 1,100 tokens of padding whose computation is thrown away. Grouping examples of similar
  length into the same batch would reduce this waste.

### Where it's called

In the training loop's `batches()` generator:

```python
yield collate([examples[j] for j in order[i : i + args.micro_batch]], pad_id)
```

Each call takes `--micro-batch` (default 4) shuffled examples and returns one padded batch, which is moved
to the GPU and fed to both models. This does the same job as passing `collate_fn=...` to a PyTorch
`DataLoader`; the script just calls it by hand.

## Related choices in `load_examples`

- **Only correct solutions** (`correct == true`) are kept by default (rejection sampling), so the student
  only imitates solutions that reach the right answer. `--keep-wrong` turns this off.
- **Too-long examples are dropped, not truncated** (`--max-len`, default 1536 tokens). A cut-off solution
  has no final answer and no `<|im_end|>`, so it would teach the student to ramble.
- **The prompt and response are tokenized separately** and then concatenated. This is safe because the
  prompt ends with `assistant\n`, which is a clean token boundary.
