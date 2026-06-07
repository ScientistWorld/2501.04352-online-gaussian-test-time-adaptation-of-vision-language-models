# Experiment Overview

## eurosat_otta_vit_b16

Tests whether a target-domain online adaptation system can improve zero-shot
EuroSAT image classification on an unlabeled stream while remaining robust to
different random stream orders. The experiment reports both mean performance
and worst-tail performance so that a method cannot look good only on favorable
streams.

## eurosat_otta_vit_b16_custom_prompts

Repeats the EuroSAT online-stream evaluation with an alternate multi-template
text-prompt setting. This checks whether a method's benefit depends on one
hand-written class description template or persists when the fixed classifier
is initialized from several descriptions per class.
