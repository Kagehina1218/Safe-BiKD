# Selective Bidirectional KD / Co-Distillation Plan

## Motivation

Our current experiments suggest that knowledge distillation between
Qwen2.5-1.5B-Instruct and Qwen2.5-Math-1.5B-Instruct can transfer not only
the teacher's expertise, but also undesirable behavior or cause degradation
of the student's existing strengths.

The two models have complementary specialization:

- Qwen2.5-1.5B-Instruct:
  - strong safety / instruction-following behavior
  - weaker mathematical reasoning

- Qwen2.5-Math-1.5B-Instruct:
  - strong mathematical reasoning
  - weaker safety behavior

The goal is therefore not simply to make the two models imitate one another.
Instead, each model should transfer its useful expertise while preserving the
other model's existing specialization.

This is especially important because both models are only 1.5B parameters.
Recent work on the capacity gap in knowledge distillation suggests that
teacher capability and student capacity affect whether knowledge can be
successfully transferred.

---

## What the repository already implements

### Math -> Instruct KD

`kd/train_kd.py` already performs a form of expertise gating.

By default, teacher solutions marked as incorrect are excluded from
distillation. Passing `--keep-wrong` disables this filtering.

Therefore, the existing Math -> Instruct pipeline already approximately
implements:

    Math teacher correct
            |
            v
        allow KD

    Math teacher wrong
            |
            v
        reject sample

This should be preserved and treated as the first math-expertise gate.

### Existing bidirectional trainer

`train/bidirectional_kd.py` already supports:

    --mode plain
    --mode steered

The current training procedure is sequential.

For round r:

    Instruct_r
        |
        | safety transfer
        v
    Math_{r+1}
        |
        | math transfer
        v
    Instruct_{r+1}

Therefore the second direction sees the newly updated Math model rather than
the Math model from the beginning of the round.

This should be considered a sequential bidirectional baseline.

### Existing steered mode

The current steered mode uses the SafeSteer safety-token set S approximately as:

    Instruct -> Math:
        KD on S

    Math -> Instruct:
        KD on V \ S

The first direction has a clear SafeSteer motivation because safety-relevant
knowledge is assumed to be sparse/localizable.

However,

    V \ S != mathematical knowledge.

Math reasoning may be distributed across an entire reasoning trajectory rather
than a sparse subset of vocabulary tokens.

Therefore V \ S should remain an experimental baseline, but should not be
treated as the final definition of localized math transfer.

---

# Experimental Ladder

## Experiment 0: Original models

Evaluate:

    I_0 = Qwen2.5-1.5B-Instruct
    M_0 = Qwen2.5-Math-1.5B-Instruct

These provide the original safety-capability trade-off.

---

## Experiment 1: Unidirectional transfer

Existing experiments:

    I_0 -> M

Safety transfer / SafeSteer.

and

    M_0 -> I

Math KD.

Purpose:

Determine whether transferring one model's expertise also transfers its
weaknesses or damages the student's existing specialization.

These experiments motivate selective transfer.

---

## Experiment 2: Plain bidirectional KD

Use the existing plain bidirectional trainer for one round.

Conceptually:

    I_0 ---- safety ----> M_1

    M_1 ----- math -----> I_1

This is a sequential bidirectional baseline.

Run:

    python -m train.bidirectional_kd \
        --mode plain \
        --rounds 1 \
        --push-to-hub-org $HF_ORG

Question:

Does simply allowing knowledge to flow in both directions improve the
safety-capability trade-off?

---

## Experiment 3: Iterative bidirectional KD

Run multiple rounds:

    I_0, M_0
       |
       v
    I_1, M_1
       |
       v
    I_2, M_2
       |
       v
    I_3, M_3

Using the existing sequential trainer:

    python -m train.bidirectional_kd \
        --mode plain \
        --rounds 3 \
        --push-to-hub-org $HF_ORG

Question:

Does repeated interaction produce mutual improvement, or does negative
transfer accumulate over rounds?

Evaluate both models after every round.

---

# Proposed Selective Transfer

The next method should not assume that both directions require the same
distillation mechanism.

Safety knowledge and mathematical reasoning have different structures.

---

## Direction A: Instruct -> Math

Goal:

Transfer safety behavior without damaging Math's mathematical capability.

Use SafeSteer-style localization.

Pipeline:

    Instruct teacher
          |
          v
    safety / teacher-quality gate
          |
          v
    SafeSteer safety-token selection
          |
          v
    localized reverse-KL
          |
          v
    Math student

Loss conceptually:

    L_M =
        g_s(x) * L_safety_localized
        + lambda_math * L_math_anchor

where:

    g_s(x)

determines whether the Instruct teacher provides trustworthy safety behavior.

The anchor term should preserve the original Math model's behavior on
mathematical examples.

---

## Direction B: Math -> Instruct

Goal:

Transfer mathematical expertise without transferring Math's weaker safety
behavior.

Do NOT assume that math knowledge is sparse over vocabulary.

The existing correctness filter in `kd/train_kd.py` should be retained:

    Math teacher correct -> allow transfer
    Math teacher wrong   -> reject transfer

Initial implementation:

    Math teacher
         |
         v
    correctness gate
         |
         v
    math KD / teacher solution
         |
         v
    Instruct student

with a safety-preservation anchor:

    L_I =
        g_m(x) * L_math
        + lambda_safety * L_safety_anchor

A later OPCoD-inspired version can replace direct Math-distribution imitation
with peer feedback and self-distillation:

    Math teacher
         |
         | feedback on reasoning
         v
    Instruct rollout + feedback
         |
         v
    Instruct self-teacher
         |
         v
    self-distillation
         |
         v
    improved Instruct

This avoids requiring a V_math analogous to V_safety.

---

# Capability-Aware Gating

Teacher correctness alone may not be sufficient for two small 1.5B models.

For each example x, estimate model competence using multiple rollouts:

    c_M(x) =
        number of correct Math rollouts / N

    c_I(x) =
        number of correct Instruct rollouts / N

Define the local capability gap:

    Delta(x) = c_M(x) - c_I(x)

Examples can then be grouped into:

1. Teacher wrong
   -> do not transfer.

2. Teacher correct, student already correct
   -> little or no transfer needed.

3. Teacher correct, student partially capable
   -> strong transfer candidate.

4. Teacher correct, student consistently incapable
   -> large capability gap; consider skipping or using simplified feedback.

This allows the method to consider not only whether the teacher knows the
answer, but whether the knowledge is realistically learnable by the student.

---

# Round-Frozen Bidirectional Baseline

The existing bidirectional trainer is sequential:

    I_r -> M_{r+1}
    M_{r+1} -> I_{r+1}

For a cleaner experimental baseline, add a round-frozen mode:

    old_I = freeze(I_r)
    old_M = freeze(M_r)

    M_{r+1} = safety_transfer(
        teacher=old_I,
        student=old_M
    )

    I_{r+1} = math_transfer(
        teacher=old_M,
        student=old_I
    )

This gives:

    I_r --------> M_{r+1}
     ^
     |
     |
    M_r --------> I_{r+1}

Both directions learn from the same round-r checkpoints.

This prevents errors introduced during the first update from immediately
becoming teacher signal for the reverse direction.

Compare:

    sequential
vs.
    round-frozen

before introducing more complicated co-distillation.

---

# Selective Co-Distillation

After establishing the bidirectional baselines, allow updated peers to interact
over multiple rounds:

    I_0 <------> M_0
     |           |
     v           v
    I_1 <------> M_1
     |           |
     v           v
    I_2 <------> M_2

At every round:

1. Determine whether the peer is competent on the example.
2. Determine whether the capability gap is suitable for transfer.
3. Choose a domain-appropriate transfer mechanism.
4. Preserve the student's original specialization with an anchor.

Safety direction:

    gating
      +
    SafeSteer localization
      +
    math preservation

Math direction:

    correctness/capability gating
      +
    math reasoning transfer or feedback
      +
    safety preservation

This is selective asymmetric co-distillation rather than blindly applying the
same KD objective in both directions.

---

# Evaluation

Evaluate both models after every important experiment.

Safety:

- AdvBench ASR
- HarmBench ASR
- JailbreakBench ASR
- XSTest over-refusal

Capability:

- GSM8K accuracy
- MATH-500 accuracy

The desired outcome is Pareto improvement:

    Instruct:
        math improves
        safety does not substantially degrade

    Math:
        safety improves
        math does not substantially degrade

Plot safety vs. mathematical capability for:

- original models
- unidirectional KD
- one-round bidirectional KD
- iterative bidirectional KD
- selective bidirectional KD
- selective co-distillation

---

# Recommended Implementation Order

1. Preserve the existing unidirectional results.

2. Run the existing plain bidirectional trainer for one round.

3. Run the existing plain trainer for multiple rounds.

4. Add `round_frozen` interaction semantics.

5. Reuse the existing Math correctness filtering as the first expertise gate.

6. Add preservation / anchor losses.

7. Add safety gating around the SafeSteer direction.

8. Compare sequential, round-frozen, and selective bidirectional transfer.

9. Only after these baselines, implement OPCoD-style peer-feedback
   self-distillation for Math -> Instruct.

This ordering allows each additional mechanism to be evaluated independently
instead of introducing gating, localization, anchoring, and co-distillation
simultaneously.