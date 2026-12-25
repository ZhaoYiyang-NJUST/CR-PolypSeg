# CR-PolypSeg: Counterfactual Reward Learning for Reasoning-Driven Polyp Segmentation

[Introduction](#1-introduction) · [Method](#2-method-overview) · [Dataset](#3-dataset) · [Results](#4-experimental-results) · [Training and evaluation](#5-training-and-evaluation)

## 1. Introduction

**Does the reasoning text a model generates actually improve its segmentation mask?** A high Dice score alone cannot answer this question. **CR-PolypSeg** compares two predictions from the same model for the same image and query: one with the generated reasoning and one with that text removed. During reinforcement learning, the model receives a reward for positive Dice gains from retaining the text, alongside a reward for mask quality.

### Highlights

- **Stage-aware segmentation.** Three spatial tokens capture lesion location, contrast with surrounding tissue, and boundary detail. A cross-stage dialogue adapter turns these representations into segmentation prompts and feature modulation coefficients.
- **Benchmark.** The dataset pairs 12,006 endoscopic images with segmentation masks and clinician-reviewed, three-stage descriptions.
- **Segmentation accuracy.** CR-PolypSeg achieves **87.10% mean Dice** on 1,186 test images and **63.22%** on the 145 hard and very-hard images, the highest scores on these two measures among the evaluated language-based pipelines.
- **Contribution of reasoning.** On very-hard images, adding the counterfactual reward increases the mean Dice gain from retaining reasoning text from **0.41 to 6.31 percentage points**.

## 2. Method Overview

### 2.1. Framework

Given an endoscopic image and a task query, **Qwen2.5-VL-3B-Instruct** generates a description in three stages:

1. **Global:** describe the scene and approximate lesion location.
2. **Contrast:** distinguish the lesion from surrounding tissue and similar-looking structures.
3. **Focus:** describe fine-grained morphology and boundaries.

A dedicated spatial token follows each stage. The cross-stage dialogue adapter uses cross-attention to combine the three token representations. It produces sparse prompts for the **MedSAM2** mask decoder and stage-specific feature-wise linear modulation (FiLM) coefficients for visual features. Each refined representation also receives auxiliary localization supervision.

<p align="center">
  <img src="figs/framework.png" width="100%" alt="CR-PolypSeg architecture and counterfactual reward training">
</p>

### 2.2. Counterfactual Training

For a fixed image, query, and checkpoint, CR-PolypSeg recomputes contextual representations and masks under two conditions:

- **Full:** use the original generated response.
- **Stripped:** remove only the reasoning text from the three stages, preserving the structural tags, spatial tokens, and bounding-box answer.

For ground-truth mask $G$, the signed Dice difference is:

```math
\Delta_{\mathrm{CF}} = \mathrm{Dice}(M^{\mathrm{full}}, G) - \mathrm{Dice}(M^{\mathrm{stripped}}, G).
```

Training proceeds in two stages:

1. **Supervised fine-tuning (SFT):** jointly train response generation, segmentation, and stage-wise localization.
2. **Reinforcement learning (RL):** combine the composite reward with segmentation supervision on selected sampled responses. The counterfactual component is $r_{\mathrm{cf}} = w_d(t)\max(0,\Delta_{\mathrm{CF}})$ for Dice on a 0–1 scale. Its weight is zero for easy images, stays at 1 for medium images, and increases linearly from 1 to 1.5 for hard and very-hard images. Easy images still contribute through the other rewards.

At inference, CR-PolypSeg generates a single response using greedy decoding. It requires neither a ground-truth mask nor a second prediction with the text removed. The predicted bounding box is a localization output, not a prompt for the mask decoder.

### 2.3. Qualitative Results

<p align="center">
  <img src="figs/Qualitative.png" width="100%" alt="Polyp segmentation comparisons with ground truth in green and predictions in blue">
</p>

Green indicates the annotated foreground and blue indicates model predictions. The examples include large lesions, lesions near image boundaries, and small or dispersed regions.

## 3. Dataset

> **Dataset: Coming soon.** We will add the download link here when the dataset is available.

### 3.1. Benchmark Construction

We collected **23,045** image–mask pairs from 12 source collections. Pair-level pixel-hash deduplication left **22,684** pairs. We retained **13,518** pairs with out-of-fold (OOF) Dice below 95% and excluded **1,512** during reasoning annotation, leaving **12,006** samples.

Each original image and its augmented variants stay in the same split. All frames from a given video sequence also stay together. The same grouping rules apply to the folds used for difficulty assessment.

### 3.2. Source Composition and Splits

Counts refer to retained samples, not original dataset sizes. EndoScene and its pre-augmented collection are listed separately.

| Source collection | Train | Validation | Test |
|---|---:|---:|---:|
| NeoPolyp-Small | 550 | 65 | 69 |
| CVC-300 | 21 | 0 | 2 |
| CVC-ClinicDB | 92 | 10 | 17 |
| CVC-ColonDB | 80 | 8 | 6 |
| EDD2020 | 48 | 6 | 7 |
| EndoScene | 115 | 12 | 17 |
| EndoScene (pre-augmented) | 3,932 | 492 | 499 |
| ETIS-LaribPolypDB | 27 | 4 | 4 |
| Kvasir-Capsule-SEG | 9 | 2 | 1 |
| Kvasir-SEG | 362 | 44 | 49 |
| PolypDB | 1,950 | 237 | 239 |
| SUN-SEG | 2,475 | 279 | 276 |
| **Total** | **9,661** | **1,159** | **1,186** |

### 3.3. Difficulty and Reasoning Annotations

Difficulty reflects the performance of an auxiliary U-Net with a ResNet-34 encoder. In five-fold grouped cross-validation, each image is scored by a model trained on the other four folds.

| Difficulty | OOF Dice (%) |
|---|---|
| Very-hard | Below 60 |
| Hard | 60 to below 80 |
| Medium | 80 to below 90 |
| Easy | 90 to below 95 |

Each sample includes a task query, a three-stage description, a segmentation mask, and one reference box enclosing the entire annotated foreground.

Qwen3.6-Plus generates descriptions from stage-specific instructions and mask-overlaid images. GPT-4o scores clinical accuracy, completeness, logical coherence, agreement between the described location and the mask, and conciseness. An unweighted mean score of at least 4.0 passes automated screening.

Failed descriptions are regenerated and rescored up to twice. If all three attempts fail, two clinicians with colonoscopy experience provide the description. Both clinicians review every retained description and revise it when necessary. Samples with unresolved substantive disagreements are excluded.

## 4. Experimental Results

Dice (%) is computed per image and averaged over the relevant images. **Overall** covers 1,186 test images. **Hard+VH** pools all 145 hard and very-hard images rather than averaging the two subset means.

### 4.1. Trained Language-Based Pipelines

| Method | Overall Dice (%) |
|---|---:|
| Qwen2.5-VL-3B (SFT) | 84.36 |
| VLM-R1-REC-3B (SFT) | 84.65 |
| LISA-7B | 62.32 |
| MedFuse-Seg | 86.12 |
| **CR-PolypSeg** | **87.10** |

The two box-supervised SFT baselines use the first valid predicted box to prompt MedSAM2. They receive no pixel-level segmentation supervision during adaptation. Images without a valid box receive Dice 0. LISA and MedFuse-Seg retain their native segmentation architectures and supervised mask objectives. The comparison therefore covers pipelines with different architectures and supervision.

### 4.2. Comparison with Visual-Only Models

| Method | Overall | Hard | Very-hard | Hard+VH |
|---|---:|---:|---:|---:|
| nnU-Net | 78.67 | 60.90 | 25.33 | 42.74 |
| PraNet | 88.55 | **79.81** | 45.01 | 62.05 |
| SSFormer | 88.05 | 76.45 | 43.76 | 59.77 |
| ASGNet | **89.13** | 77.34 | 46.03 | 61.36 |
| CR-PolypSeg | 87.10 | 77.47 | **49.55** | **63.22** |

ASGNet has the highest overall Dice and PraNet leads on hard images. CR-PolypSeg has the highest Dice on very-hard images and on the pooled Hard+VH subset.

### 4.3. Effect of the Counterfactual Reward

Both RL runs start from the same Stage-1 checkpoint and retain the stage localization reward. **Text gain** is the signed full-minus-stripped Dice difference within each checkpoint, in percentage points (pp), without clipping or difficulty weighting.

| Stage-2 configuration | Overall | Hard | Very-hard | Hard+VH | Hard text gain (pp) | Very-hard text gain (pp) |
|---|---:|---:|---:|---:|---:|---:|
| RL without counterfactual reward | 85.58 | 73.12 | 42.72 | 57.61 | 0.39 | 0.41 |
| RL with counterfactual reward | 87.10 | 77.47 | 49.55 | 63.22 | 4.03 | 6.31 |

Adding the counterfactual reward improves full-response Dice by **4.35 pp on hard images** and **6.83 pp on very-hard images**. With the reasoning text removed, the corresponding improvements are 0.71 and 0.93 pp.

### 4.4. Reasoning-Text Interventions

Keeping the final checkpoint, image, query, stage tags, spatial tokens, and bounding-box answer fixed, we changed only the reasoning text.

| Reasoning text | Overall Dice (%) |
|---|---:|
| Original image-specific reasoning | **87.10** |
| Fixed neutral statements | 84.16 |
| Reasoning removed | 83.70 |
| Reasoning from another image | 83.14 |

In a separate experiment, we edited one lesion attribute at a time. **Location** edits caused the largest drop in mean Dice (2.48 pp), followed by morphology (0.33 pp), boundary (0.22 pp), and color (0.17 pp). Responses without a matching expression remained unchanged and were included in the mean.

## 5. Training and Evaluation

### 5.1. Reported Setup

| Setting | Value |
|---|---|
| Framework | PyTorch |
| Training hardware | 3 × NVIDIA RTX 4090 |
| Multimodal language model | Qwen2.5-VL-3B-Instruct |
| Segmentation backbone | MedSAM2 with a Hiera-T512 image encoder |
| Stage-1 epochs / learning rate | 50 / 5e-5 |
| Stage-1 image batch size / gradient accumulation steps | 1 / 9 |
| Auxiliary localization loss weight | 0.05 |
| Stage-2 epochs / learning rate | 2 / 2e-6 |
| Stage-2 images per input / sampled responses per image and query | 1 / 4 |
| Sampling temperature / top-p | 0.8 / 0.9 |
| Reference-policy regularization / structural-token bonus / segmentation loss weights | 0.5 / 0.05 / 0.3 |
| Test-time decoding | Greedy |

The segmentation image encoder stays frozen in both stages. The MLLM's LoRA parameters, cross-stage dialogue adapter, and mask decoder are trainable. Auxiliary localization heads are trained in Stage 1 and frozen in Stage 2. A frozen copy of the Stage-1 policy serves as the reference policy during RL.

The full reward weights are **0.05** (format), **0.20** (bounding box), **0.68** (mask), **0.12** (counterfactual), **0.10** (stage localization), and **0.05** (spatial consistency).

### 5.2. Evaluation Protocol and Inference Cost

The input is an endoscopic image and a task query without target location or appearance cues. The model predicts a mask from one greedily generated response. Evaluation uses the entire annotated foreground.

CR-PolypSeg has **4.35B parameters** including the segmentation backend. After five warm-up runs, profiling on 100 test images with one RTX 4090 per process, batch size 1, and up to 512 new tokens yielded **8.86 GiB** mean per-image peak allocated GPU memory and **39.2 ms/token**. The latter divides mean end-to-end latency by mean generated-token count; it is not isolated decoding speed.

[Back to top](#cr-polypseg-counterfactual-reward-learning-for-reasoning-driven-polyp-segmentation)
