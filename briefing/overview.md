# Overview

- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->
# Overview

This workspace reproduces the core idea of "Online Gaussian Test-Time
Adaptation of Vision-Language Models": improve zero-shot CLIP classification on
unlabeled online test streams by retaining confident pseudo-labeled features and
combining Gaussian feature likelihoods with CLIP priors.

The packaged benchmark runs OGA and a zero-shot CLIP baseline on CIFAR-10 with
multiple shuffled streams, then reports mean accuracy and ETA, the paper's
worst-tail robustness metric.
