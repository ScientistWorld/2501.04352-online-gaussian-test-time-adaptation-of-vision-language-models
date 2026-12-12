# Overview

This workspace targets `core_claim_plus` for "Online Gaussian Test-Time
Adaptation of Vision-Language Models": a fixed zero-shot CLIP classifier can be
improved during unlabeled online inference by retaining confident stream
features and combining Gaussian feature likelihoods with CLIP priors, with
fixed hyper-parameters, and the gain should hold on unlucky streams too
(Expected Tail Accuracy).

The benchmark is EuroSAT with the paper's own test split and class names.
Methods are online adapters that the evaluator runs itself on frozen CLIP
features, one batch at a time, on 100 random streams; every number is computed
by the evaluator from the predictions. Three settings are scored with one
fixed configuration per method: ViT-B/16 with the standard prompt (the paper's
main table), ViT-B/16 with the paper's custom prompt ensemble, and ViT-B/32
with the standard prompt (the paper's supplementary backbone study). Methods
are compared at a fixed memory budget (the size of an OGA cache of 8 samples
per class). The development split and the hidden held-out split are disjoint
EuroSAT images with identical class counts.
