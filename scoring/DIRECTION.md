# Research Direction

## Research Problem

Improve online test-time adaptation of a frozen vision-language classifier:
how can an unlabeled stream of image embeddings, seen once and in small
batches, make a zero-shot CLIP classifier more accurate on later images,
without labels at test time, with one configuration for every setting, and
without failing on unlucky stream orders? (The development split's labels may
be used to develop and choose a method; the scores cannot tell a choice that
only suits EuroSAT from one that would hold on other datasets.)

## Approach Scope

Work in the paper's problem family: online adaptation in the embedding space
of a fixed CLIP model. Methods may change how stream samples are selected,
summarised, weighted, or combined with the zero-shot prior, how much they
trust the adapted model as the stream evolves (the paper itself points to a
cache-state-dependent likelihood weight), or how the class-conditional
feature model is estimated, as long as they stay online, within the memory
budget, and use one configuration for every setting.

## Out of Bounds

- Fine-tuning or replacing the CLIP encoders, other backbones, extra prompts.
- Using EuroSAT labels at test time or looking images up in the public dataset.
- Offline/transductive processing of the whole split, revisiting past
  predictions, or carrying state across streams.
- Switching configuration per experiment.
