# Bidirectional KD Implementation Plan

This document describes the implementation changes for extending the existing
bidirectional KD code.

The existing implementation in:

    train/bidirectional_kd.py

should remain available as a baseline.

The first new implementation should introduce a round-frozen bidirectional
training mode before adding more complicated selective co-distillation.

---

## 1. Existing Sequential Behavior

The current bidirectional trainer performs the two directions sequentially.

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

Therefore:

    Math_{r+1} = safety_transfer(
        teacher=Instruct_r,
        student=Math_r
    )

followed by:

    Instruct_{r+1} = math_transfer(
        teacher=Math_{r+1},
        student=Instruct_r
    )

The important consequence is that the second direction immediately learns
from the newly modified Math model.

If the first transfer introduces undesirable behavior, that behavior can
immediately become teacher signal in the reverse direction.

Keep this behavior as:

    interaction_mode = sequential

It is an important baseline.

---

## 2. Round-Frozen Bidirectional KD

Add a second interaction mode:

    interaction_mode = round_frozen

At the beginning of each round, freeze the current pair:

    old_instruct = Instruct_r
    old_math = Math_r

Both directions must use these same checkpoints as their teachers/students.

Compute:

    Math_{r+1} = safety_transfer(
        teacher=old_instruct,
        student=old_math
    )

and independently:

    Instruct_{r+1} = math_transfer(
        teacher=old_math,
        student=old_instruct
    )

Only after both transfers finish do we advance the round:

    Instruct_r = Instruct_{r+1}
    Math_r = Math_{r+1}

Graphically:

                 safety
    Instruct_r -----------> Math_{r+1}

       Math_r -----------> Instruct_{r+1}
                 math

The two outputs are siblings produced from the same round-r pair.

This prevents changes introduced in one direction from immediately
contaminating the teacher in the reverse direction.

---

## 3. Proposed CLI

Extend:

    train/bidirectional_kd.py

with:

    --interaction-mode {sequential,round_frozen}

Default:

    sequential

This preserves the behavior of existing commands.

Example baseline:

    python -m train.bidirectional_kd \
        --mode plain \
        --interaction-mode sequential \
        --rounds 1 \
        --push-to-hub-org $HF_ORG

Round-frozen comparison:

    python -m train.bidirectional_kd \
        --mode plain \
        --interaction-mode round_frozen \
        --rounds 1 \
        --push-to-hub-org $HF_ORG

Multi-round comparison:

    python -m train.bidirectional_kd \
        --mode plain \
        --interaction-mode round_frozen \
        --rounds 3 \
        --push-to-hub-org $HF_ORG

---

## 4. Pseudocode

Current sequential behavior:

```python
instruct = initial_instruct
math = initial_math

for round_idx in range(num_rounds):

    math = safety_transfer(
        teacher=instruct,
        student=math,
    )

    instruct = math_transfer(
        teacher=math,
        student=instruct,
    )

    evaluate(instruct, math)