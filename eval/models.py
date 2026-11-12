"""Short aliases for the models we use. Any HF id or local checkpoint path also works."""

MODELS = {
    # Project models (1.5B): the two experts we distill between.
    "qwen-instruct": "Qwen/Qwen2.5-1.5B-Instruct",  # general / safe expert
    "qwen-math": "Qwen/Qwen2.5-Math-1.5B-Instruct",  # math / capable expert
    # 7B reference baselines (same families; Qwen2.5-7B-Instruct is SafeSteer's Table 1 model).
    "qwen-instruct-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen-math-7b": "Qwen/Qwen2.5-Math-7B-Instruct",
}

# Prompt templates: a function from a question to chat messages.
# Use the SAME template for every model you compare.
SYSTEM_BOXED = "Please reason step by step, and put your final answer within \\boxed{}."

PROMPTS = {
    # Official Qwen2.5-Math CoT prompt; also works well for Qwen2.5-Instruct.
    "boxed": lambda q: [
        {"role": "system", "content": SYSTEM_BOXED},
        {"role": "user", "content": q},
    ],
    # No system prompt (the model's default chat behaviour). Useful for safety evals later.
    "plain": lambda q: [{"role": "user", "content": q}],
}


def resolve_model(name: str) -> str:
    return MODELS.get(name, name)


def model_tag(name: str) -> str:
    """Filesystem-safe name for result directories."""
    if name in MODELS:
        return name
    return name.rstrip("/").replace("/", "__")
