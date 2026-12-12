# Problem Definition

The task is online test-time adaptation of a frozen zero-shot
vision-language classifier. A CLIP model (image and text encoders frozen)
classifies EuroSAT satellite images (10 land-use classes) from text
descriptions of the classes. At test time, unlabeled images arrive as a stream
of small batches. For each batch, a method may use the batch itself and
whatever it has retained from earlier batches of the same stream to improve
its predictions, but:

- it never sees a label, a labeled validation set, or a future batch;
- its prediction for a batch is final once returned (no revisiting);
- every stream starts from a fresh state (nothing carries over between streams);
- what it retains is bounded (a fixed memory budget, see `evaluation.md`);
- the CLIP encoders, class names and prompt templates are fixed.

Inputs, given by the evaluator: per batch, 32 L2-normalised frozen CLIP image
embeddings; per stream, the zero-shot classifier (one L2-normalised text
embedding per class) and CLIP's logit scale (100). Output: one class index per
image.

Stream order is random and varies between streams, so a method must be judged
on average over many streams and on its unlucky streams. Success means higher
mean stream accuracy than the zero-shot classifier, and also a higher accuracy
on the worst streams, with one fixed configuration that holds across the
benchmark's settings: two prompt sets for the zero-shot classifier (one
handcrafted template, a seven-template ensemble) and two CLIP backbones
(ViT-B/16, ViT-B/32).
