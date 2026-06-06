# Problem Definition

The task is online test-time adaptation for zero-shot vision-language image
classification. A fixed CLIP model receives an unlabeled stream of target-domain
test images. For each incoming batch, the system may use the current images and
state retained from earlier stream batches to improve predictions, but it does
not receive target labels or a labeled validation set for tuning.

This benchmark uses the EuroSAT RGB classification dataset with CLIP ViT-B/16.
The target output is one predicted class per image in each stream. Stream order
is randomized across multiple runs so that evaluation measures both average
performance and behavior under unfavorable stream orders.

Success means improving zero-shot classification accuracy on the unlabeled
EuroSAT stream while respecting the online setting: fixed pretrained CLIP
weights, no labeled target validation search, bounded stream memory, and
consistent prompt and preprocessing choices.
