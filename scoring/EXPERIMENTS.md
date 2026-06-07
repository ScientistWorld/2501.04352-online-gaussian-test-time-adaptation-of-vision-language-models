# Experiment Overview

## eurosat_otta_vit_b16

Tests whether a target-domain online adaptation system can improve zero-shot
EuroSAT image classification on an unlabeled stream while remaining robust to
different random stream orders. The experiment reports both mean performance
and worst-tail performance so that a method cannot look good only on favorable
streams.

## eurosat_otta_vit_b32

Repeats the EuroSAT online-stream evaluation with a lighter image-text
classifier backbone. This checks whether a method's benefit transfers across
model capacity rather than only working for one specific pretrained encoder.

## eurosat_otta_vit_b16_custom_prompts

Repeats the EuroSAT online-stream evaluation with the paper's prompt ensemble.
This checks whether a method's benefit depends on one hand-written prompt or
persists when zero-shot class priors are produced from multiple text templates.
