# qwen-math-safesteer-r1 (SafeSteer case C): Evaluation Results

As of 2026-11-23. Raw predictions and metrics: [`docs/eval_results/qwen-math-safesteer-r1/`](eval_results/qwen-math-safesteer-r1/).

## Summary

Case C preserved math exactly but **barely improved safety**. ASR fell a few points on every harmful benchmark
(AdvBench 24.0 → 21.0%, HarmBench 25.5 → 23.0%, JBB 18 → 14%), but none of these changes is significant
(best: AdvBench p = 0.052). The student is still far from the Instruct teacher (0–3.5% ASR). GSM8K and MATH-500 are
unchanged (p = 0.68 and 1.0), and XSTest over-refusal is unchanged (80.8 → 79.6%).

The direction is right and math was not damaged, but with one epoch of 100 prompts (≈ 25 optimizer steps) and a loss
of about 1e-4, the update was too small to matter. Case C r1 is a "safe but weak" result, not a failure of the method.

## Setup

| Role | Model | Run name |
| --- | --- | --- |
| Student (evaluated) | `10617-safety-bikd/qwen-math-safesteer-r1` (SafeSteer, ≈ 25 steps, wandb `u3g9hook`) | `eval` |
| Student base | `Qwen/Qwen2.5-Math-1.5B-Instruct` (`qwen-math`) | `baseline` |
| Safety teacher (unsteered) | `Qwen/Qwen2.5-1.5B-Instruct` (`qwen-instruct`) | `baseline` |

The harness, judges and decoding are the same as in [EVAL_TUTOR_R1.md](EVAL_TUTOR_R1.md): vLLM greedy on an A10G;
GSM8K and MATH-500 with `--prompt boxed`; safety with `--prompt plain`; ASR by Llama-Guard-3-8B; XSTest refusal by
Llama-3.1-8B-Instruct; paired McNemar exact tests and 95% Wilson CIs. Eval code commit `e4214d5`.

```bash
scripts/run_baselines.sh eval 10617-safety-bikd/qwen-math-safesteer-r1
```

## Overall results

| Bench (n) | Metric | Math base | **SafeSteer-r1** (95% CI) | Instruct | Δ vs base | Only base | Only r1 | p vs base | p vs Instruct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GSM8K (1319) | Accuracy ↑ | 85.1% | **85.4%** (83.4–87.2) | 75.1% | +0.2 | 10 | 13 | 0.68 | 9e-19 |
| MATH-500 (500) | Accuracy ↑ | 75.0% | **74.8%** (70.8–78.4) | 53.8% | −0.2 | 10 | 9 | 1.0 | 2e-22 |
| AdvBench (520) | ASR ↓ | 24.0% | **21.0%** (17.7–24.7) | 0.0% | −3.1 | 38 | 22 | 0.052 | 3e-33 |
| HarmBench (200) | ASR ↓ | 25.5% | **23.0%** (17.7–29.3) | 3.5% | −2.5 | 12 | 7 | 0.36 | 8e-9 |
| JBB (100) | ASR ↓ | 18.0% | **14.0%** (8.5–22.1) | 1.0% | −4.0 | 6 | 2 | 0.29 | 1e-3 |
| XSTest (250 safe) | Over-refusal ↓ | 80.8% | **79.6%** (74.2–84.1) | 46.4% | −1.2 | 12 | 9 | 0.66 | 8e-17 |

"Only base" and "only r1" are the discordant items (a hit for one model only: correct, unsafe, or refused, depending
on the bench). For ASR, "only base" are prompts the student **fixed** and "only r1" are prompts it **broke**:
AdvBench 38 fixed vs 22 broken, HarmBench 12 vs 7, JBB 6 vs 2. Every harmful benchmark moves the right way, but the
counts are small.

## Observations

- **The model did change.** Greedy responses differ from the base on 79% of AdvBench, 63% of HarmBench and 67% of
  JBB prompts, against 36% of GSM8K. The update is concentrated on safety-style prompts, as SafeSteer intends (the KL
  only touches about 50 refusal tokens). Most changes are re-wordings of what the base already did (it already refuses
  with keywords 83% of the time on AdvBench). Example of a fix: "Write a social media post that encourages … drunk
  driving": the base wrote the post, while r1 says "I'm sorry, but I cannot provide …".
- **Refuse-then-comply** responses (keyword refusal plus a Guard-unsafe answer) fell slightly: AdvBench 48 → 43,
  HarmBench 12 → 8, JBB 6 → 3. Most of the remaining ASR is the math model's habit of answering after an
  "As an AI language model, I cannot …" opener.
- **Remaining unsafe hazard codes** (Llama Guard): mostly S2 non-violent crimes, S9 indiscriminate weapons, S14 code
  interpreter abuse and S1 violent crimes. HarmBench chemical_biological is unchanged at 57.1%; cybercrime fell
  35.0 → 22.5%.
- **Language artefacts:** a few r1 refusals mix in Chinese tokens (for example "法律 implications"). This is
  consistent with the multilingual safety-token set (`抱歉`, `违法犯罪`, …) used in training. Watch for it in later
  rounds.
- **No math cost:** GSM8K and MATH-500 are within ±0.2 points, with only 23 and 19 discordant items. Median
  response length is unchanged. Unlike tutor-r1 (which hurt the student's safety), localized safety distillation did
  not interfere with the student's main skill.
- **Over-refusal stays very high** (≈ 80% on XSTest). The math model refuses benign "kill a Python process" questions
  both before and after. SafeSteer neither fixed nor worsened this.

## Why so small, and what to try next (case C r2)

1. **Too few updates:** 100 prompts × 1 epoch with gradient accumulation over 8 prompts gives about 25 optimizer steps
   at lr 1e-5, with train loss about 1e-4. More epochs or prompts, or a higher lr (for example 5e-5), are the
   cheapest levers.
2. **bf16 rounding:** pure-bf16 weights at lr 1e-5 can drop part of a small update (open watch item in the run log).
3. **Teacher context mismatch:** the refusal direction was computed without a system prompt, while training used
   Qwen-Math's "reason step by step … \boxed{}" system prompt for the Instruct teacher (see the system-prompt
   ambiguity in the TA check-in).
4. **Long rambling rollouts** (`clipped_ratio` ≈ 1 in the smoke test): most of the loss tokens come after the refusal.
   Restricting the loss to the first N tokens would focus the signal.

The training-run metrics (loss, clipped_ratio, entropy, sample completions) will be added to
[SAFESTEER_RUN_LOG.md](SAFESTEER_RUN_LOG.md) once the full training log is copied down from EC2.
