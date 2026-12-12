# Experiment Overview

All three experiments use the same EuroSAT images and the same 100 random
stream orders per split, and are run with one fixed configuration per method.
Each reports mean stream accuracy and two tail measures (mean of the worst 10%
of streams, worst single stream), so a method cannot look good only on
favourable stream orders. Methods run under the same memory budget and see
each batch only once, in order.

## eurosat_otta_vit_b16

The main setting: does an unlabeled online stream let a frozen ViT-B/16 CLIP
classifier with the paper's handcrafted EuroSAT prompt become more accurate
than its zero-shot predictions, on average and on its worst streams?

## eurosat_otta_vit_b16_custom_prompts

Same images and features, but the zero-shot classifier comes from a generic
seven-template prompt ensemble. Checks that the benefit does not depend on one
hand-written description of the classes, and that a configuration chosen for
one classifier still works when the prior changes.

## eurosat_otta_vit_b32

Same images and prompt, a different frozen backbone (ViT-B/32, weaker zero-shot
accuracy on this data). Checks that the same fixed configuration transfers to
another embedding space instead of being tuned to one backbone.
