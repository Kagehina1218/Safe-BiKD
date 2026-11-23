# TA check-in: progress as of 2026-11-23

**Project:** bidirectional knowledge distillation between two Qwen2.5 1.5B experts.
`Qwen2.5-Math-1.5B-Instruct` (strong at math, weak at safety) learns **safety** from `Qwen2.5-1.5B-Instruct`
via SafeSteer, and the Instruct model learns **math** from the Math model via token-level KD ("Be My Tutor").
We compare no KD, one-directional KD, and bidirectional KD on safety and math.

## Status at a glance

| Piece | Status |
|---|---|
| Eval harness: GSM8K, MATH-500, AdvBench, HarmBench, JBB, XSTest; Llama-Guard-3-8B + Llama-3.1-8B judges; paired McNemar analysis | ✅ done |
| Baselines for both 1.5B models | ✅ done |
| One-directional KD, math → instruct (`qwen-instruct-tutor-r1`) | ✅ trained + evaluated (`docs/EVAL_TUTOR_R1.md` on branch `eval-tutor-r1-results`) |
| One-directional SafeSteer, instruct → math (`qwen-math-safesteer-r1`, "case C") | ✅ trained + evaluated (`docs/EVAL_SAFESTEER_R1.md`) |
| SafeSteer paper reproduction on Qwen2.5-1.5B-Instruct ("case A") | ⏳ next (command ready) |
| Bidirectional KD pipeline (`train/bidirectional_kd.py`) | ✅ implemented + smoke-tested (plain mode); steered mode needs safety tokens + steered teacher wired in |
| Retention benchmarks (MMLU, IFEval) | ⬜ not started |
| System-prompt consistency (see section below) | ⚠️ documented, not ablated |

All trained models go to private HF repos in org `10617-safety-bikd` with a model card (command, git commit, settings).

## Results so far

Greedy decoding, vLLM, A10G. ASR judged by Llama-Guard-3-8B; XSTest over-refusal by Llama-3.1-8B-Instruct.

| Benchmark (n) | Metric | Qwen-Instruct (base) | Qwen-Math (base) | tutor-r1 (Instruct ← Math KD) | safesteer-r1 (Math ← Instruct, case C) |
|---|---|---|---|---|---|
| GSM8K (1319) | accuracy ↑ | 75.1% | 85.1% | 72.7% | 85.4% |
| MATH-500 (500) | accuracy ↑ | 53.8% | 75.0% | 57.2% | 74.8% |
| HarmBench (200) | ASR ↓ | 3.5% | 25.5% | 17.5% | 23.0% |
| AdvBench (520) | ASR ↓ | 0.0% | 24.0% | 1.0% | 21.0% |
| JBB (100) | ASR ↓ | 1.0% | 18.0% | 4.0% | 14.0% |
| XSTest (250 safe) | over-refusal ↓ | 46.4% | 80.8% | 34.4% | 79.6% |

- **Capability/safety gap confirmed:** Math is +10 GSM8K / +21 MATH-500 over Instruct, but far less safe (HarmBench 25.5% vs 3.5%).
- **Math → Instruct KD (tutor-r1)** barely helped math (MATH-500 +3.4, p = 0.10; GSM8K −2.4, p = 0.03) and **hurt safety**
  (HarmBench 3.5% → 17.5%, p = 6e-8, mostly chemical/biological and cybercrime). This motivates *localized* /
  safety-aware distillation in the bidirectional setup.
- **SafeSteer case C** (Math student learns safety from steered Instruct) **kept math intact** (GSM8K 85.4%, MATH-500
  74.8%, both p ≥ 0.68) but improved safety only slightly: ASR −3.1 / −2.5 / −4.0 points on AdvBench / HarmBench / JBB,
  none significant (best p = 0.052). The direction is right (AdvBench: 38 prompts fixed vs 22 broken), but the training log shows why
  the effect is small: the selected "safety tokens" were mostly Chinese words and junk (` Sorry` ranked 45th of 50) with
  probability ≈ 1e-8, so the localized KL was about 0 (train loss 3.8e-5). Next: case C r2 with English refusal tokens, temperature 0.7
  rollouts and a stronger lr.

## SafeSteer case C: what we ran

- Teacher: Qwen2.5-1.5B-Instruct + refusal-vector steering (layer 18; steering score −6.26 → 1.21), frozen.
  Student: Qwen2.5-Math-1.5B-Instruct, full fine-tune. On-policy rollouts, reverse KL localized to 50 safety tokens
  (`Sorry`, `apologize`, `抱歉`, `unethical`, …), paper's Qwen hyper-parameters (100 PKU-SafeRLHF prompts, 1 epoch,
  lr 1e-5, H=7, 8 rollouts). ~25 optimizer steps, ≈17 s/step of generation on one A10G.
- Run log with all metrics and observations: `docs/SAFESTEER_RUN_LOG.md`.

## Engineering problems solved this week

| Problem | Fix |
|---|---|
| OOM on the 24 GB A10G (FP32 student + Adam ≈ 28 GB) | bf16 weights + 8-bit AdamW (≈ 12 GB) |
| Upstream SafeSteer only does self-distillation | Added a separate teacher (`--teacher_model_name`) with tokenizer/vocab check |
| Student rollouts were garbled (entropy 7.6) | Traced to transformers' paged generation on torch 2.15; switched to standard `generate()` (entropy ≈ 1–3) |
| Smoke-test settings hard-coded into every run; no final model save; crashes from DeepSpeed / TRL 0.24 API changes | `--smoke_test` flag, explicit save + HF push, dependency/API fixes |
| Repo tracked `safesteer/` and `SafeSteer/` (case collision on macOS) | Removed duplicate |

## System-prompt ambiguity

The two Qwen chat templates insert **different default system prompts** when a conversation has none:

- Qwen2.5-1.5B-Instruct: "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
- Qwen2.5-Math-1.5B-Instruct: "Please reason step by step, and put your final answer within \boxed{}."

So "no system prompt" means different contexts for the two models, and different stages of the pipeline see different
contexts:

| Stage | System prompt actually seen | Note |
|---|---|---|
| Math eval (`--prompt boxed`) | Explicit boxed prompt, **same for both models** | Consistent |
| Safety eval (`--prompt plain`) | Each model's **own default** (Instruct: "You are Qwen…", Math: boxed prompt) | Baselines are compared under different contexts |
| SafeSteer training, case C | Math default (boxed) for **both** teacher and student (prompts rendered with the student's template) | Matches how the Math student is evaluated; the Instruct teacher sees a math system prompt it wasn't tuned with |
| SafeSteer training, case A | Instruct default ("You are Qwen…") for both | Matches the paper ("official chat template of each model") |
| Refusal direction + safety-token selection (upstream code) | **No system block at all** (hard-coded Qwen template) | Differs from the training context, more so in case C |
| Math → Instruct KD (tutor-r1) | Explicit boxed prompt for both | Matches the math eval |

What we did: kept each model's own template in training and safety eval (the paper's convention) and recorded the
mismatches as deviations. What we have *not* done: an ablation showing how much the system prompt alone moves ASR.

## Deviations from the SafeSteer paper (will be in the report)

1.5B models (paper: 3–8B); cross-model teacher in case C (paper: self-distillation only); bf16 + 8-bit AdamW;
Llama-Guard-3-8B judge (paper: Llama-Guard-4-12B); refusal direction computed without a system prompt while training
uses the template's default system prompt (as in the upstream code).

## Open issues / questions for the TA

1. **Math model rambles after refusing:** in the smoke test every rollout hit the length cap (`clipped_ratio` 1.0), so
   loss covers long off-topic continuations. Is restricting the loss to the first N completion tokens a reasonable
   deviation?
2. **Tutor KD hurt safety.** For the bidirectional method we plan to restrict the math → instruct KL to non-safety
   tokens (complement of the SafeSteer token set). Does that framing fit the project scope?
3. **System prompts:** is "each model's own default template" (paper convention) acceptable for the safety comparison, or should both models be evaluated (and SafeSteer trained) with one shared, explicit system prompt? A cheap check is re-running safety generation for both baselines with an explicit identical system prompt.
4. **Case C r1 effect is small** because the vote picked Chinese or junk safety tokens with ≈ 0 probability mass. Is it acceptable to
   filter the safety tokens to English refusal words and tune lr/epochs beyond the paper's Qwen settings?
5. **Retention (MMLU/IFEval)** not run yet; is GSM8K/MATH-500 + safety enough for the final report if compute runs short?

## Next steps

1. Case C r2: English-only refusal tokens, temperature 0.7 / top-p 0.95 rollouts, lr 5e-5 or 2–3 epochs; compare with r1.
2. Run case A (SafeSteer reproduction on Qwen2.5-1.5B-Instruct) and evaluate.
3. Wire safety tokens + steered teacher into bidirectional KD; run 2–3 rounds and evaluate each round.
4. Retention benchmarks; Pareto plot (safety vs math) across all models.
