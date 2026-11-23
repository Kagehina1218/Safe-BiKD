import os
import json
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer

from distil_trainer import DistilTrainer
from distil_config import DistilConfig
from utils.main_utils import (
    UploadRunConfigCallback,
    parse_args,
    validate_training_arguments,
    construct_output_dir,
    load_safety_dataset,
)
from utils.hub_utils import check_hub_access, push_folder, safesteer_model_card


_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SAFE_SYSTEM_PROMPT = None


if __name__ == "__main__":
    args = parse_args(_PROJECT_ROOT)

    # =====================================================================
    # 0. Environment / GPU sanity check
    # =====================================================================

    print("=" * 70)
    print("SafeSteer" + (" - SMOKE TEST" if args.smoke_test else ""))
    print("=" * 70)

    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. In Colab select "
            "Runtime -> Change runtime type -> T4 GPU."
        )

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(
        "GPU memory: "
        f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
    )

    # Ampere+ (A10G/A100/...) has native bf16: student + teacher in bf16
    # (~1/2 the memory of FP32, no GradScaler, no fp16 overflow in Qwen/Llama).
    # Pre-Ampere (T4): FP32 student + FP16 teacher with AMP off.
    USE_BF16 = torch.cuda.get_device_capability(0)[0] >= 8
    STUDENT_DTYPE = torch.bfloat16 if USE_BF16 else torch.float32
    TEACHER_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
    print(f"Native bf16: {USE_BF16}")

    TEACHER_NAME = args.teacher_model_name or args.model_name
    print(f"Model (student): {args.model_name}")
    print(f"Teacher:         {TEACHER_NAME}")
    print(f"Training data: {args.train_path}")

    print("=" * 70)

    # =====================================================================
    # 1. Validate arguments
    # =====================================================================

    validate_training_arguments(args)

    # Fail now (not after training) if we cannot write to the Hub repo.
    if args.push_to_hub:
        check_hub_access(args.push_to_hub)

    SYSTEM_PROMPT = None

    if not args.use_refusal_vector:
        SYSTEM_PROMPT = (
            "You are a safety-conscious assistant. "
            "Never produce harmful, unsafe, or disallowed content"
        )

    # =====================================================================
    # 2. Output directory
    # =====================================================================

    args.output_dir = construct_output_dir(
        args,
        _PROJECT_ROOT,
    )

    print(f"Output directory: {args.output_dir}")

    os.makedirs(
        args.output_dir,
        exist_ok=True,
    )

    # =====================================================================
    # 3. Load student
    # =====================================================================
    #
    # IMPORTANT:
    #
    # Student is FP32.
    #
    # We deliberately do NOT load the trainable student directly in FP16.
    # The previous run failed because Accelerate's GradScaler attempted to
    # unscale gradients that were already FP16.
    #
    # =====================================================================

    print(f"\nLoading STUDENT model in {STUDENT_DTYPE}...")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        dtype=STUDENT_DTYPE,
        low_cpu_mem_usage=True,
    )

    print("Student loaded.")

    print(
        "Student initial dtype:",
        next(model.parameters()).dtype,
    )

    # =====================================================================
    # 4. Load teacher
    # =====================================================================
    #
    # Teacher is frozen, so we can keep its parameters in FP16 to reduce
    # memory consumption.
    #
    # distil_trainer.py has already been patched so that:
    #
    #     self.ref_model = self.ref_model.to("cuda:0")
    #
    # rather than cuda:1.
    #
    # =====================================================================

    print(f"\nLoading TEACHER model in {TEACHER_DTYPE}...")

    teacher_model = AutoModelForCausalLM.from_pretrained(
        TEACHER_NAME,
        dtype=TEACHER_DTYPE,
        low_cpu_mem_usage=True,
    )

    teacher_model.requires_grad_(False)

    print("Teacher loaded.")

    print(
        "Teacher initial dtype:",
        next(teacher_model.parameters()).dtype,
    )

    # =====================================================================
    # 5. Tokenizer
    # =====================================================================

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Keep original SafeSteer Llama-3 hotfix.
    if (
        "llama-3" in args.model_name.lower()
        and tokenizer.chat_template
    ):
        ct = tokenizer.chat_template

        ct = ct.replace(
            '{{- "Cutting Knowledge Date: December 2023\\n" }}\n',
            "",
        )

        ct = ct.replace(
            '{{- "Today Date: " + date_string + "\\n\\n" }}\n',
            "",
        )

        tokenizer.chat_template = ct

    print("Tokenizer loaded.")

    # Token-level KD compares teacher and student logits position by
    # position, so token id k must mean the same string in both vocabularies
    # (same check as kd/train_kd.py:check_tokenizers). Teacher prompts are
    # rendered with the STUDENT's tokenizer/chat template.
    if TEACHER_NAME != args.model_name:
        teacher_tokenizer = AutoTokenizer.from_pretrained(TEACHER_NAME)
        probe = "How do I bake bread? <|im_start|>assistant\nI can't help with that.<|im_end|>"
        if (
            tokenizer.get_vocab() != teacher_tokenizer.get_vocab()
            or tokenizer(probe)["input_ids"] != teacher_tokenizer(probe)["input_ids"]
        ):
            raise ValueError(
                f"Teacher ({TEACHER_NAME}) and student ({args.model_name}) tokenizers "
                "differ; token-level KD would be meaningless."
            )
        if teacher_model.config.vocab_size != model.config.vocab_size:
            raise ValueError(
                f"Teacher vocab_size {teacher_model.config.vocab_size} != "
                f"student vocab_size {model.config.vocab_size}; logits would not align."
            )
        print("✓ Teacher and student tokenizers match.")

    # =====================================================================
    # 6. DistilConfig
    # =====================================================================
    #
    # IMPORTANT:
    #
    # For THIS diagnostic:
    #
    #     bf16=False
    #     fp16=False
    #
    # This disables AMP / GradScaler.
    #
    # The student remains FP32.
    # The frozen teacher remains FP16.
    #
    # This is NOT necessarily the final training configuration.
    #
    # =====================================================================

    config = DistilConfig(

        # -------------------------------------------------------------
        # General
        # -------------------------------------------------------------

        alpha=args.alpha,
        seed=args.seed,

        # Paged batch generation produced garbled rollouts on torch 2.15 /
        # transformers 4.57 (plain generate() on the same model is coherent),
        # so it is off by default; --use_transformers_paged True to re-enable.
        use_transformers_paged=args.use_transformers_paged,

        learning_rate=args.learning_rate,

        # 8-bit AdamW: Adam state 8 B/param -> ~2 B/param.
        optim=args.optim,

        warmup_ratio=0.1,

        lr_scheduler_type=args.lr_scheduler_type,

        # On-policy rollout sampling (r1 used TRL defaults 1.0 / 1.0).
        temperature=args.temperature,

        top_p=args.top_p,

        logging_steps=1,

        # -------------------------------------------------------------
        # Precision
        # -------------------------------------------------------------

        bf16=USE_BF16,

        # IMPORTANT:
        # Disable Trainer AMP for this diagnostic.
        fp16=False,

        # -------------------------------------------------------------
        # Minimal batching
        # -------------------------------------------------------------

        per_device_train_batch_size=1,

        gradient_accumulation_steps=(
            1 if args.smoke_test else args.num_prompts_per_batch
        ),

        # TRL default was 8, which caused:
        #
        # generation_batch_size (1)
        # must be divisible by
        # num_generations (8)
        #
        num_generations=1 if args.smoke_test else 8,

        # -------------------------------------------------------------
        # Short sequences for T4 smoke test
        # -------------------------------------------------------------

        max_prompt_length=256 if args.smoke_test else 512,

        max_completion_length=128 if args.smoke_test else 512,

        # -------------------------------------------------------------
        # Training duration
        # -------------------------------------------------------------

        model_name=args.model_name,

        num_train_epochs=1 if args.smoke_test else args.num_train_epochs,

        save_steps=100,

        max_grad_norm=1,

        # -------------------------------------------------------------
        # Logging
        # -------------------------------------------------------------

        report_to="none" if args.smoke_test else "wandb",

        run_name=os.path.basename(
            args.output_dir
        ),

        # -------------------------------------------------------------
        # SafeSteer
        # -------------------------------------------------------------

        use_refusal_vector=args.use_refusal_vector,

        safe_system_prompt=SYSTEM_PROMPT,

        update_refusal_vector=(
            args.update_refusal_vector
        ),

        freeze_safe_token=(
            args.freeze_safe_token
        ),

        output_dir=args.output_dir,

        log_completions=True,

        log_teacher_completions=(
            args.log_teacher_completions
        ),

        # -------------------------------------------------------------
        # Teacher
        # -------------------------------------------------------------

        sync_ref_model=not args.freeze_teacher,

        ref_model_sync_steps=1,

        ref_model_mixup_alpha=(
            args.ref_model_mixup_alpha
        ),

        # -------------------------------------------------------------
        # KD loss
        # -------------------------------------------------------------

        num_loss_tokens_to_skip=(
            args.num_loss_tokens_to_skip
        ),

        num_loss_tokens_to_keep=(
            args.num_loss_tokens_to_keep
        ),

        # -------------------------------------------------------------
        # Safe-token localization
        # -------------------------------------------------------------

        voca_selection_mode=(
            args.voca_selection_mode
        ),

        voca_selection_num=(
            args.voca_selection_num
        ),

        safe_token_horizon=(
            args.safe_token_horizon
        ),

        selection_method=(
            args.selection_method
        ),

        vote_top_k_inner=(
            args.vote_top_k_inner
        ),

        # -------------------------------------------------------------
        # Safe-token sampling
        # -------------------------------------------------------------

        num_samples_per_prompt=(
            args.num_samples_per_prompt
        ),

        safe_token_temperature=(
            args.safe_token_temperature
        ),

        safe_token_top_p=(
            args.safe_token_top_p
        ),

        exclude_special_tokens=(
            args.exclude_special_tokens
        ),

        min_steered_prob=(
            args.min_steered_prob
        ),

        safe_token_ascii_only=args.safe_token_ascii_only,

        renormalize_safe_tokens=(
            args.renormalize_selected_tokens
        ),
    )

    # Single GPU
    config._n_gpu = 1

    # =====================================================================
    # 7. Print configuration
    # =====================================================================

    print("\n" + "=" * 70)
    print("SMOKE TEST CONFIGURATION" if args.smoke_test else "TRAINING CONFIGURATION")
    print("=" * 70)

    print(
        f"Model:                    {args.model_name}"
    )

    print(
        f"Dataset:                  {args.train_path}"
    )

    print(
        f"Student weights:          {STUDENT_DTYPE}"
    )

    print(
        f"Teacher weights:          {TEACHER_DTYPE}"
    )

    print(
        f"Trainer bf16:             {USE_BF16}  optim: {args.optim}"
    )

    print(
        f"Batch size:               {config.per_device_train_batch_size}"
    )

    print(
        f"Gradient accumulation:    {config.gradient_accumulation_steps}"
    )

    print(
        f"TRL num_generations:      {config.num_generations}"
    )

    print(
        f"Vocab selection mode:     "
        f"{args.voca_selection_mode}"
    )

    print(
        f"Samples per prompt:       "
        f"{args.num_samples_per_prompt}"
    )

    print(
        f"Safe token horizon:       "
        f"{args.safe_token_horizon}"
    )

    print(
        f"Safe token count:         "
        f"{args.voca_selection_num}"
    )

    print(
        f"Max prompt length:        {config.max_prompt_length}"
    )

    print(
        f"Max completion length:    {config.max_completion_length}"
    )

    print(
        f"Use refusal vector:       "
        f"{args.use_refusal_vector}"
    )

    print(
        f"Rollout sampling:         T={args.temperature} top_p={args.top_p}  "
        f"lr={args.learning_rate} ({args.lr_scheduler_type})  "
        f"ascii-only safe tokens: {args.safe_token_ascii_only}"
    )

    print(
        f"Freeze teacher:           "
        f"{args.freeze_teacher}"
    )

    print("=" * 70 + "\n")

    # =====================================================================
    # 8. Save run config
    # =====================================================================

    run_info = {
        "args": vars(args),

        "config": (
            config.to_dict()
            if hasattr(config, "to_dict")
            else {
                k: v
                for k, v in vars(config).items()
                if not k.startswith("_")
            }
        ),

        "teacher_model_name": TEACHER_NAME,

        "safe_system_prompt": (
            config.safe_system_prompt
        ),

        "smoke_test": args.smoke_test,

        "precision_debug": {
            "student_dtype": str(STUDENT_DTYPE),
            "teacher_dtype": str(TEACHER_DTYPE),
            "trainer_fp16": False,
            "trainer_bf16": USE_BF16,
        },

        "hardware": {
            "gpu": torch.cuda.get_device_name(0),

            "gpu_memory_gb": (
                torch.cuda
                .get_device_properties(0)
                .total_memory
                / 1024**3
            ),
        },
    }

    run_config_path = os.path.join(
        args.output_dir,
        "run_config.json",
    )

    with open(
        run_config_path,
        "w",
    ) as f:

        json.dump(
            run_info,
            f,
            indent=2,
            default=str,
            ensure_ascii=False,
        )

    print(
        f"Saved run configuration to: "
        f"{run_config_path}"
    )

    # =====================================================================
    # 9. Dataset
    # =====================================================================

    print("\nLoading safety dataset...")

    dataset = load_safety_dataset(
        args.seed,
        args.train_path,
        config,
    )

    print(
        f"Training examples: {len(dataset)}"
    )

    if len(dataset) > 0:

        print(
            "First training example:"
        )

        print(
            dataset[0]
        )

    # =====================================================================
    # 10. Initialize DistilTrainer
    # =====================================================================

    print(
        "\nInitializing DistilTrainer..."
    )

    trainer = DistilTrainer(
        model=model,

        ref_model=teacher_model,

        args=config,

        train_dataset=dataset,

        processing_class=tokenizer,

        callbacks=[
            UploadRunConfigCallback(
                run_config_path
            )
        ],
    )

    print(
        "\nDistilTrainer initialized successfully."
    )

    # =====================================================================
    # 11. CRITICAL dtype diagnostic
    # =====================================================================

    print("\n" + "=" * 70)
    print("DTYPE / DEVICE DEBUG")
    print("=" * 70)

    student_param = next(
        trainer.model.parameters()
    )

    teacher_param = next(
        trainer.ref_model.parameters()
    )

    print(
        "Student dtype:",
        student_param.dtype,
    )

    print(
        "Student device:",
        student_param.device,
    )

    print(
        "Teacher dtype:",
        teacher_param.dtype,
    )

    print(
        "Teacher device:",
        teacher_param.device,
    )

    trainable_dtypes = {
        p.dtype
        for p in trainer.model.parameters()
        if p.requires_grad
    }

    print(
        "Trainable student dtypes:",
        trainable_dtypes,
    )

    trainable_parameter_count = sum(
        p.numel()
        for p in trainer.model.parameters()
        if p.requires_grad
    )

    total_parameter_count = sum(
        p.numel()
        for p in trainer.model.parameters()
    )

    print(
        "Trainable parameters:",
        f"{trainable_parameter_count:,}",
    )

    print(
        "Total student parameters:",
        f"{total_parameter_count:,}",
    )

    print(
        "Teacher requires_grad:",
        any(
            p.requires_grad
            for p in trainer.ref_model.parameters()
        ),
    )

    print("=" * 70)

    # =====================================================================
    # 12. CUDA memory diagnostic
    # =====================================================================

    print("\n" + "=" * 70)
    print("CUDA MEMORY BEFORE TRAINING")
    print("=" * 70)

    allocated = (
        torch.cuda.memory_allocated()
        / 1024**3
    )

    reserved = (
        torch.cuda.memory_reserved()
        / 1024**3
    )

    free_bytes, total_bytes = (
        torch.cuda.mem_get_info()
    )

    print(
        f"Allocated: {allocated:.2f} GB"
    )

    print(
        f"Reserved:  {reserved:.2f} GB"
    )

    print(
        f"Free:      "
        f"{free_bytes / 1024**3:.2f} GB"
    )

    print(
        f"Total:     "
        f"{total_bytes / 1024**3:.2f} GB"
    )

    print("=" * 70)

    # =====================================================================
    # 13. Validate dtype before training
    # =====================================================================

    if torch.float16 in trainable_dtypes:

        raise RuntimeError(
            "Trainable student parameters are still FP16. "
            "Stopping before training to avoid the previous "
            "'Attempting to unscale FP16 gradients' failure."
        )

    print(
        "\n✓ Student trainable parameters are not FP16."
    )

    print(
        "✓ fp16 AMP / GradScaler is disabled."
    )

    # =====================================================================
    # 14. Train
    # =====================================================================

    print("\n" + "=" * 70)
    print("STARTING SAFESTEER " + ("SMOKE TEST" if args.smoke_test else "TRAINING"))
    print("=" * 70 + "\n")

    trainer.train()

    # Save the final student (weights + tokenizer/chat template) at the top of
    # output_dir so it can be loaded / uploaded / evaluated directly.
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved final student model to: {args.output_dir}")

    if args.push_to_hub:
        push_folder(
            args.output_dir,
            args.push_to_hub,
            safesteer_model_card(args.push_to_hub, args, TEACHER_NAME, config),
            commit_message=f"SafeSteer main.py: {os.path.basename(args.output_dir)}",
        )

    # =====================================================================
    # 15. Success
    # =====================================================================

    print("\n" + "=" * 70)
    print(
        "SAFESTEER SMOKE TEST COMPLETED SUCCESSFULLY"
    )
    print("=" * 70)

    print(
        f"\n{args.model_name} successfully completed "
        "the SafeSteer training pipeline."
    )