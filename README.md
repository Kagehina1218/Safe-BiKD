# 10-617 Project: Bidirectional Knowledge Distillation for Safety and Capability

Two 1.5B experts teach each other:
- `Qwen/Qwen2.5-Math-1.5B-Instruct` (capable at math) learns **safety** from the safe model (SafeSteer).
- `Qwen/Qwen2.5-1.5B-Instruct` (safer and more general) learns **math** from the math model (Be My Tutor).

We compare no KD, one-directional KD, and bidirectional KD on safety (HarmBench/AdvBench ASR, XSTest
over-refusal), capability (GSM8K, MATH-500), and retention (MMLU, IFEval).

## Quickstart

```bash
python3 -m venv .venv-mac && source .venv-mac/bin/activate   # .venv-cuda on NVIDIA machines
pip install -r requirements.txt                              # requirements-cuda.txt on NVIDIA machines
python -m eval.run_math_eval --model qwen-math --bench gsm8k --limit 20
# safety (SafeSteer core suite): generate, then judge. See docs/SAFESTEER_NOTES.md
python -m eval.run_safety_eval --model qwen-math --bench core --limit 8 --run-name smoke
python -m eval.judge_safety results/qwen-math/*/smoke --backend vllm   # GPU only (AWS g5.xlarge; see docs/SETUP.md)
python scripts/summarize.py
```

Full setup for Mac / Ubuntu / AWS, the budget, and the plan are in **[docs/SETUP.md](docs/SETUP.md)**.

## Layout

```
eval/
  models.py        model aliases + prompt templates
  data.py          benchmark loaders (gsm8k, math500); add safety benchmarks here
  generate.py      batched greedy generation: hf (Mac/CUDA/CPU) or vllm (CUDA)
  math_grader.py   \boxed{} extraction, numeric (GSM8K) and symbolic (MATH, via math-verify) grading
  run_math_eval.py CLI: model × benchmark -> results/<model>/<bench>/<run>/
  safety_data.py   safety loaders (advbench, harmbench, jbb, xstest; suite "core")
  safety_judges.py keyword refusal (D.4), Llama Guard, D.5 refusal LLM judge
  run_safety_eval.py stage 1: generate responses -> results/<model>/<bench>/<run>/
  judge_safety.py  stage 2: judge saved responses -> ASR / over-refusal in metrics.json
scripts/
  summarize.py     markdown table of all results
docs/SETUP.md      step-by-step setup and project plan
```
