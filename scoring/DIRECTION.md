# Research Direction

## Research Problem

Improve online test-time adaptation for fixed vision-language image
classifiers. The core question is how an unlabeled test stream can be used to
improve future predictions without target labels, data augmentations, or
dataset-specific validation tuning.

## Approach Scope

Scientist agents should work in the same problem family as the paper: online
adaptation of fixed CLIP image/text embeddings. Methods may change how stream
samples are selected, summarized, calibrated, or combined with zero-shot
predictions, as long as they remain online test-time adaptation methods for the
same fixed classifier and EuroSAT stream.

## Out of Bounds

- Fine-tuning CLIP image or text encoder weights on EuroSAT labels.
- Replacing CLIP ViT-B/16 with a larger or different pretrained model.
- Using supervised EuroSAT training, external labeled data, or test-label
  hyperparameter tuning.
- Switching to a standard supervised classifier trained for EuroSAT, which
  sidesteps the paper's online adaptation question.
