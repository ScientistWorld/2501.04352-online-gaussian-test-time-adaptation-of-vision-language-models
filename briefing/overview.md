# Overview

This workspace reproduces the core claim of "Online Gaussian Test-Time
Adaptation of Vision-Language Models": a fixed zero-shot CLIP classifier can be
improved during unlabeled online inference by retaining confident stream
features and combining Gaussian feature likelihoods with CLIP priors.

The packaged benchmark runs OGA and a zero-shot CLIP baseline on EuroSAT with
CLIP ViT-B/16, then reports mean accuracy and ETA, the paper's worst-tail
robustness metric. A second EuroSAT target with CLIP ViT-B/32 is prepared to
test the same claim across a lighter backbone; this reproduced artifact is
included as a mixed expansion result. The reference target is the paper's
EuroSAT standard-prompt result: OGA improves over zero-shot accuracy while
using a small fixed cache and no target-label hyperparameter search.
