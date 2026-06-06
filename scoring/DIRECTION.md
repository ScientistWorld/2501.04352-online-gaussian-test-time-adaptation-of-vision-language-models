# Research Direction

## Research Problem

Improve online test-time adaptation for fixed vision-language image
classifiers. The core question is how an unlabeled test stream can be used to
improve future predictions without target labels, data augmentations, or
dataset-specific validation tuning.

## Core Contribution

The paper's contribution is a black-box embedding-space adaptation rule that
uses confident stream observations to update the classifier online while
retaining zero-shot priors. Scientist agents should work on this same problem:
unlabeled online adaptation of fixed CLIP features.

## Approach Scope

Methods must operate on fixed CLIP image/text embeddings and online stream
state. They may change how stream samples are selected, summarized, calibrated,
or combined with zero-shot predictions, as long as the method remains an online
test-time adaptation method for the same fixed classifier.

## Out of Bounds

- Fine-tuning CLIP image or text encoder weights on CIFAR-10 labels.
- Replacing CLIP with a larger or different pretrained model.
- Using supervised CIFAR-10 training, external labeled data, or test-label
  hyperparameter tuning.
- Switching to a standard supervised classifier trained for CIFAR-10, which
  sidesteps the paper's online adaptation question.
