# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
# Problem Definition

The task is online test-time adaptation for zero-shot vision-language image
classification. A fixed CLIP model receives an unlabeled stream of test images
from a target classification dataset. For each incoming batch, the system may
use the current images and information retained from earlier stream batches to
improve predictions, but it does not receive target labels or a labeled
validation set for tuning.

The reusable benchmark in this workspace uses CIFAR-10 test images as an
accessible scaled substitute for the paper's larger image classification
datasets. The target output is one predicted class per image in each stream.
The stream order is randomized across multiple runs so that evaluation measures
both typical performance and poor-tail behavior.

Future methods must use the same data split, class names, prompt format, and
CLIP feature extraction interface when comparing against the reproduced scores.
