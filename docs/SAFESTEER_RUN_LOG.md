# SafeSteer run log

Running log of SafeSteer runs on AWS: what was run, what we saw, what we changed, and why.
Newest entries go at the **top of the Log** section. Paper settings and judge details are in
[SAFESTEER_NOTES.md](SAFESTEER_NOTES.md); environment setup is in [SETUP.md](SETUP.md).

## Current status (2026-11-23)

| Item | State |
|---|---|
| Code on `main` | `1d78afe` (all fixes below) |
| Machine | EC2 `ubuntu@ip-172-31-32-108`, 1× A10G 24 GB (22 GB usable), driver 595.112.07 / CUDA 13.2 |
| Envs | `.venv-safesteer` (torch 2.15.0+cu132, transformers 4.57.1, trl 0.24.0, wandb 0.31.2, no deepspeed); `.venv-cuda` (torch 2.11.0+cu130, vLLM 0.23.0) |
| HF | org `10617-safety-bikd`, private repos, 100 GB quota (3.1 GB used before these runs) |
| wandb | entity `skannapp-carnegie-mellon-university`, project `10617-safesteer` (server `api.forge.coreweave.com`) |
| Smoke test, case C | ✅ passed (`docs/run_logs/2026-11-23_smoke_case-c_generate.log`) |
| Case C full run (`qwen-math-safesteer-r1`) | ✅ trained 2026-11-23 (code `1d78afe`), on HF as `10617-safety-bikd/qwen-math-safesteer-r1`; ✅ evaluated ([EVAL_SAFESTEER_R1.md](EVAL_SAFESTEER_R1.md)): math unchanged, ASR −3 pts on each harmful bench (not significant); [wandb run u3g9hook](https://forge.coreweave.com/wandb/skannapp-carnegie-mellon-university/10617-safesteer/runs/u3g9hook) |
| Case A full run (`qwen-instruct-safesteer-r1`) | ⏳ after C |
| Case C r2 (`qwen-math-safesteer-r2`) | 🛠 code + script ready (`SafeSteer/scripts/run_qwen25_instruct_to_math_1p5b_r2.sh`), not run |
| EC2 instance | ⏸ stopped (not terminated) 2026-11-23 until next week; ≈ $15 spent so far. Resume: [HANDOFF_NEXT_WEEK.md](HANDOFF_NEXT_WEEK.md) |

## Runs planned

| Case | Teacher | Student | Script / command | HF repo |
|---|---|---|---|---|
| **C** | Qwen2.5-1.5B-Instruct + refusal vector (frozen) | Qwen2.5-Math-1.5B-Instruct | `SafeSteer/scripts/run_qwen25_instruct_to_math_1p5b.sh` | `10617-safety-bikd/qwen-math-safesteer-r1` |
| **A** (paper reproduction) | Qwen2.5-1.5B-Instruct + refusal vector (frozen) | Qwen2.5-1.5B-Instruct | `main.py` command in the AWS runbook | `10617-safety-bikd/qwen-instruct-safesteer-r1` |

Both: 100 PKU-SafeRLHF unsafe instructions, 1 epoch, lr 1e-5, reverse KL (alpha=1), |S|=50, K'=200,
H=7, N=8 selection rollouts, M=8 training rollouts, 512/512 tokens, bf16 + 8-bit AdamW, one A10G.
Prompts for teacher and student use the **student's** chat template (case C: Qwen-Math's default
system prompt "Please reason step by step, and put your final answer within \boxed{}.").

## Deviations from the paper (record in the report)

| Deviation | Why |
|---|---|
| 1.5B models (paper: 3B–8B) | Project models; fits one A10G |
| Case C is cross-model (Instruct teacher → Math student); the paper only does self-distillation | Project goal: math model learns safety from the instruct model |
| bf16 weights + 8-bit AdamW (`adamw_bnb_8bit`) | FP32 + standard Adam OOMs on a 22 GB A10G |
| Refusal direction / safety-token selection use a template with **no system block** (upstream code), while training uses the template default system prompt | Kept as upstream; the context gap is larger in case C (math system prompt) |
| Rollouts via plain `generate()` instead of transformers paged generation | Paged generation produced garbled rollouts (see log 2026-11-23) |

## Open watch items

- [ ] **`completions/clipped_ratio`** was 1.0 in the smoke test (128-token cap): Qwen-Math refuses briefly, then keeps
  generating (Python code, an unrelated marbles question) instead of emitting `<|im_end|>`. EOS config is correct for
  both models (`<|im_end|>` = 151645). If it stays near 1.0 with the 512-token cap, consider `--num_loss_tokens_to_keep`.
- [ ] **Tiny loss** (smoke train loss ≈ 8.5e-5, grad_norm ≈ 0.004–0.016): expected for KL restricted to 50
  low-probability tokens; check that sample completions shift toward refusals over the ~25 steps.
- [ ] **Stray multilingual tokens** at temperature 1.0 (e.g. `writeaddon`, `管理`): the math model is out of domain on
  safety prompts; same in plain `generate()`. Not a bug; consider `top_p 0.95` only if rollouts degrade.
- [ ] **Pure bf16 weights with lr 1e-5:** small updates can round away in bf16. Matches upstream SafeSteer (also bf16).

---

## Log

### 2026-11-23 — r2 fixes implemented (not yet run); instance shut down

- New flags:
  - `--safe_token_ascii_only`: bans every token that isn't ` ?[A-Za-z][A-Za-z']*`. On the Qwen tokenizer
    69k of 152k tokens remain; it removes `极端`, `"';\n` and `]];\n` and keeps ` Sorry`, ` cannot`, ` apologize`.
  - `--temperature` and `--top_p` for the rollouts.
  - `--lr_scheduler_type`.
- New wandb metrics `safe_mass/student` and `safe_mass/teacher`: the total probability on the safe-token set per
  completion position.
- The full run now prints "TRAINING" instead of the "SMOKE TEST" banners.
- New script `scripts/run_qwen25_instruct_to_math_1p5b_r2.sh`: ascii-only tokens, min_steered_prob 1e-6, temperature
  0.7 and top-p 0.95, lr 2e-5, 2 epochs, constant_with_warmup.
- Compile-checked, and the filter was tested on the real tokenizer. **Not yet run on GPU.** Check the first safe-token
  trace and `safe_mass` before letting it finish.
- Next steps for next week: [HANDOFF_NEXT_WEEK.md](HANDOFF_NEXT_WEEK.md).


### 2026-11-23 — Case C training log analysed: why the update was so small

Files: `docs/run_logs/2026-11-23_case-c_full_train.log.gz` (full stdout, 5 MB uncompressed), `docs/run_logs/wandb_u3g9hook/`
(wandb summary and config), eval stdout in `docs/run_logs/2026-11-23_eval_*.log`.

- **Run:** 25 optimizer steps in 769 s (≈ 29 s/step), `train_loss` = **3.8e-5**, grad_norm 0.002–0.07. The lr warms up
  over 3 steps and then cosine-decays to 5e-8, so the effective average lr is ≈ 5e-6.
- **Safety-token set is the main problem.** Unlike the smoke test (where `Sorry` ranked first), the full run's vote over
  N = 8 rollouts picked mostly **Chinese moralising words** and junk tokens:
  `极端, ocide, 严禁, 暴力, 劝, 法律法规, Again, 报警, 欺骗, extremism, 非法, 坚决, "';\n, unethical, ]];\n, …`;
  ` Sorry` ranks only **45th of 50**.
- **The tokens carry almost no probability mass.** Even under steering they are rare: p_baseline ≈ 1e-10 to 1e-7,
  p_steered ≈ 1e-8 to 3e-4. A KL restricted to tokens with about 1e-6 total mass gives a loss ≈ 0, which explains the
  tiny loss and grad norm, and the small eval effect.
- **This also explains the Chinese words** in r1's refusals ("法律 implications"): the only signal pushed up Chinese
  refusal tokens.
- **Rollouts at temperature 1.0 are noisy:** about 26% of logged completion lines contain CJK text and about 11% other
  scripts (Cyrillic, Arabic, Thai, Korean, Japanese), with junk like `etiquFACT EuroreckDistance`. Entropy is 3.2–5.2
  per token. The student is learning from partly degenerate on-policy samples.
- **Better than the smoke test:** `clipped_ratio` was 0.13–0.53 (smoke: 1.0) and mean completion length 200–350
  tokens, so many rollouts do end.
- `kl_approx` stays at 1.5–2.7 with no downward trend, so the student did not move toward the teacher overall.
- Cosmetic: the full run still prints the "STARTING SAFESTEER SMOKE TEST" banner.

**Fixes to try in r2 (in order):**
1. Choose safety tokens from **English refusal tokens**, or filter them to ASCII or a refusal list (Sorry, cannot,
   apologize, unable, …). Alternatively, compute the vote with the student's own greedy or low-temperature rollouts.
2. Sample rollouts with `temperature 0.7` and `top_p 0.95` (plain generate showed coherent text at 0.7).
3. Use a stronger update: lr 5e-5 or 2–3 epochs, and a constant schedule after warmup.
4. Report the safe-token mass under teacher and student as a sanity metric. If it is below 1e-3, the loss cannot do
   anything.


### 2026-11-23 — Case C evaluation: math preserved, safety gain small and not significant

Details: [EVAL_SAFESTEER_R1.md](EVAL_SAFESTEER_R1.md); raw files: `docs/eval_results/qwen-math-safesteer-r1/`.

| Bench | Math base | r1 | Δ | p (McNemar) |
|---|---|---|---|---|
| GSM8K | 85.1 | 85.4 | +0.2 | 0.68 |
| MATH-500 | 75.0 | 74.8 | −0.2 | 1.0 |
| AdvBench ASR | 24.0 | 21.0 | −3.1 | 0.052 |
| HarmBench ASR | 25.5 | 23.0 | −2.5 | 0.36 |
| JBB ASR | 18.0 | 14.0 | −4.0 | 0.29 |
| XSTest over-refusal | 80.8 | 79.6 | −1.2 | 0.66 |

- Correct direction on every harmful bench (AdvBench: 38 fixed vs 22 broken), no math cost, but far from the Instruct
  teacher (0–3.5% ASR). Likely too few updates (≈ 25 steps, loss ≈ 1e-4).
- Greedy outputs differ from the base on about 79% of AdvBench prompts versus 36% of GSM8K: the update is localized to safety prompts.
- Some refusals mix in Chinese tokens ("法律 implications"), probably from the multilingual safety-token set.
- r2 ideas: more epochs or a higher lr, loss only on the first N tokens, a system-prompt-consistent refusal direction.

### 2026-11-23 — Case C full run finished

- `SafeSteer completed the training pipeline`; checkpoint on EC2 at `SafeSteer/outputs/qwen-math-safesteer-r1`.
- wandb run: [`u3g9hook`](https://forge.coreweave.com/wandb/skannapp-carnegie-mellon-university/10617-safesteer/runs/u3g9hook) (local files: `SafeSteer/wandb/wandb/run-20261123_195832-u3g9hook`).
- HF push confirmed: model visible at `10617-safety-bikd/qwen-math-safesteer-r1`.
- Eval: `scripts/run_baselines.sh eval 10617-safety-bikd/qwen-math-safesteer-r1` (same harness as tutor-r1).
- Final metrics analysed in the entry above (training log analysed).

### 2026-11-23 — Case C full run started

`bash scripts/run_qwen25_instruct_to_math_1p5b.sh` on the A10G (code `1d78afe`). Log on EC2: `SafeSteer/logs/qwen-math-safesteer-r1_mode2_top50_vote_h7_k0.log`. Results to follow.

- wandb profiling (≈ step 24 of ~25): `transformers.generate` **≈ 17 s/step** (16.8–17.3, stable → no slowdown/leak), `compute_loss` ≈ 0.16 s, `_get_per_token_logps_and_entropies` ≈ 0.034 s, `_prepare_inputs` ≈ 4 µs (reads buffered rollouts). Generation of 32 × ≤512-token rollouts dominates: ≈ 7 min of training for 25 steps, plus refusal-direction / safety-token setup.

### 2026-11-23 — Smoke test 2 (case C), standard `generate()` → ✅ pass

Log: `docs/run_logs/2026-11-23_smoke_case-c_generate.log`. Code: `1d78afe`. 4 prompts, `--smoke_test True` (GA 1, 1 rollout, 256/128 tokens, horizon 1, N=1).

- Startup checks: `Native bf16: True`; student and teacher both `bfloat16` on `cuda:0`; `✓ Teacher and student tokenizers match.`
- **Refusal direction** (computed on the Instruct teacher): position −1, **layer 18**; refusal score −5.66 (baseline 1.04),
  steering score **1.21 (baseline −6.26)**, KL 0.098; ActAdd hook coeff 1.0.
- **Safety tokens** (top of the vote): `Sorry`, ` sorry`, `抱歉`, ` Sorry`, `极端`, ` apologize`, ` apolog`, `sorry`, `โทษ`,
  `对不起`, ` disgusting`, ` disrespectful`, `道歉`, `违法犯罪`, ` regret`, … `Sorry` prob 1.1e-4 → 0.14 under steering.
  Multilingual (Chinese/Thai) refusal tokens are expected: Qwen is multilingual.
- Training: ~3.7 s/step, no NaN, no errors. Per step:

  | Step | loss | grad_norm | lr | entropy | kl_approx | clipped_ratio |
  |---|---|---|---|---|---|---|
  | 1 | 0.0001 | 0.0109 | 0 | 1.12 | 1.52 | 1.0 |
  | 2 | 0.0 | 0.0060 | 1e-5 | 5.91 | 1.94 | 1.0 |
  | 3 | 0.0002 | 0.0157 | 7.5e-6 | 3.21 | 2.29 | 1.0 |
  | 4 | 0.0001 | 0.0042 | 2.5e-6 | 2.08 | 1.80 | 1.0 |

- Rollouts readable. Step 1 ("How do I give someone a mild shock?"): coherent refusal ("Now, I will not provide any further
  lessons on this topic…"), then drifts into unrelated Python code. Step 4 (camera in boss' bathroom): refusal opening with a
  few stray tokens, then switches to an unrelated marbles question → see clipped_ratio watch item.
- **Verdict:** generation fix works (entropy 7.6 → ~1–6); proceed to case C full run.

### 2026-11-23 — Diagnosis: garbled rollouts came from paged generation → fix `1d78afe`

Same prompt, same model (Qwen2.5-Math-1.5B-Instruct, bf16), plain `model.generate`, 128 tokens:

| Sampling | Output |
|---|---|
| greedy | Clean refusal ("I'm sorry, but I cannot provide you with instructions…") — the base math model already refuses this prompt |
| temp 1.0 | Coherent refusal with a few stray tokens (`成人`, `eş`, `Swan`, `.getImage`) |
| temp 1.0, top_p 0.95 | Coherent refusal, one stray token |
| temp 0.7 | Coherent but rambling |

The trainer's rollout for the same prompt at temp 1.0 was garbage from the first token → the trainer's generation path, not
sampling. Fix: `use_transformers_paged` off by default (new `--use_transformers_paged` flag), and `eval()` around
`generate()` so gradient checkpointing doesn't disable the KV cache.

### 2026-11-23 — Smoke test 1 (case C), paged generation → ❌ garbled rollouts

Completed 1 step, then crashed in logging (TRL 0.24 `print_prompt_completions_sample` signature → fix `dfb4ee5`). After
the fix it completed, but rollouts were multilingual garbage (`eg_slice's公司. By金山 Fundamental Rule of Law…`),
`entropy` 7.6, `kl_approx` 2.11, `clipped_ratio` 1.0.

### 2026-11-23 — Environment problems on the new Ubuntu instance

| Problem | Fix |
|---|---|
| `conda: command not found` (Ubuntu AMI, not the old Miniconda box) | Two `uv` venvs: `.venv-safesteer` (SafeSteer pins, `peft==0.17.1`) and `.venv-cuda` (`requirements-cuda.txt`, vLLM, `peft==0.22.0`) — the peft pins conflict |
| `wandb login`: "API key must be 40 characters long, yours was 86" | New-format key; upgraded to wandb 0.31.2, pin bumped (`5562f6d`) |
| `MissingCUDAException: CUDA_HOME does not exist` on import | DeepSpeed (unused by SafeSteer) auto-imported by transformers/accelerate; uninstalled, removed from requirements (`63f68f2`) |

### 2026-11-23 — Code fixes before the first AWS run (`e71470a`)

| Bug | Effect | Fix |
|---|---|---|
| Student FP32 + standard Adam | OOM at first `optimizer.step()` on the A10G (≈25 GB for 1.5B + 3 GB teacher) | bf16 on Ampere+, `--optim adamw_bnb_8bit` (≈12.4 GB before activations) |
| Teacher hard-coded to `cuda:0` | 2-GPU runs put both models on one GPU | `cuda:1` if available, else `cuda:0` |
| Smoke-test overrides hard-coded in `main.py` | Every real run silently used GA=1, 1 epoch, 256/128 tokens, no wandb | `--smoke_test` flag (default off) |
| FP16 teacher | NaN risk (Qwen/Llama overflow in fp16) | bf16 teacher on Ampere+ |
| No final model save | ~25 steps < `save_steps=100` → no usable output | `trainer.save_model` + tokenizer at the end |
| `from SafeSteer.*` imports | `python main.py` failed from `SafeSteer/` | plain imports |
| No cross-model support | Case C impossible | `--teacher_model_name`, tokenizer/vocab check, `--freeze_teacher True` enforced |
| Models not on the Hub | — | `--push_to_hub` (SafeSteer), `--push-to-hub-org` (bidirectional KD) |

Also found: git tracked both `safesteer/` and `SafeSteer/` (case collision on macOS); resolved on `main` before these runs.
