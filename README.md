# TinyCLIP Knowledge Distillation (CLIP ViT-B/32 → TinyCLIP ViT-8M/16)

Knowledge distillation of **TinyCLIP ViT-8M-16-Text-3M** (student, 23.4M params) from **OpenAI CLIP ViT-B/32** (teacher, 151.3M params) for fast, lightweight image–text retrieval.

- **Distilled Model Weights:** [Davit22419/tinyclip-distilled](https://huggingface.co/Davit22419/tinyclip-distilled)

---

## 1. Motivation: Baseline CLIP vs. TinyCLIP

Before distillation, both pretrained models were benchmarked on **Flickr8k test** (1,000 images, 5,000 captions) on a T4 GPU:

| Metric | CLIP ViT-B/32 | TinyCLIP ViT-8M/16 | Ratio / Diff |
| :--- | :---: | :---: | :---: |
| Parameters (M) | 151.28 | **23.45** | **6.5× smaller** |
| Weights GPU Memory, fp32 (MB) | 577.08 | **89.46** | **6.5× smaller** |
| Image Latency, batch=1 (ms) | 8.28 | **6.64** | **1.25× faster** |
| Text Latency, batch=1 (ms) | 8.63 | **2.29** | **3.76× faster** |
| Flickr8k I→T R@1 (%) | 70.6 | 58.6 | -12.0 |
| Flickr8k T→I R@1 (%) | 53.8 | 41.1 | -12.7 |

TinyCLIP is significantly faster and lighter, but lags behind CLIP in retrieval quality. The goal of this project is to close that quality gap via knowledge distillation while keeping TinyCLIP's speed and footprint.

---

## 2. Distillation Methodology

### Loss Function
The teacher (`openai/clip-vit-base-patch32`) is frozen, and the student (`TinyCLIP-ViT-8M-16-Text-3M`) is trained with a combined contrastive and soft-logit distillation objective:

$$\mathcal{L} = (1 - \alpha)\,\mathcal{L}_{\text{contrastive}} + \alpha\,\mathcal{L}_{\text{distill}}$$

where $\mathcal{L}_{\text{distill}}$ matches the student's image-to-text and text-to-image similarity distributions to the teacher's softmax logits.

### Gradient Alignment Check
Before training, gradient cosine similarity between $\nabla \mathcal{L}_{\text{contrastive}}$ and $\nabla \mathcal{L}_{\text{distill}}$ was measured across 4 batches to verify that the two objectives do not conflict:

- **Overall model:** `0.530 – 0.714`
- **Image encoder:** `0.520 – 0.732`
- **Text encoder:** `0.556 – 0.616`

All cosine similarities are strongly positive, confirming constructive gradient alignment.

### Hyperparameter Search ($\alpha$) & Training
- **Metric (`rSum`):** Sum of six recall metrics — `I→T R@1 + R@5 + R@10` and `T→I R@1 + R@5 + R@10` (maximum possible value: **600**).
- **Dataset:** COCO 2017 Train (118,287 images, 5 captions each) and 2,000-image COCO Val split.
- **$\alpha$ Search (10 min each on T4 GPU, starting from initial val rSum `370.2 / 600`):**
  - $\alpha = 0.0$ → `370.2` → `410.3`
  - **$\alpha = 0.3$ → `370.2` → `414.1` (selected)**
  - $\alpha = 0.5$ → `370.2` → `411.9`
  - $\alpha = 0.7$ → `370.2` → `408.2`
- **Main Training:** 2.5 hours on T4 GPU, batch size `256`, AdamW (`lr=1e-5`, cosine schedule with 200-step warmup, fp16 autocast).
- **Validation Progress:** COCO Val rSum improved from **370.2** to **447.7** (out of 600).

---

## 3. Evaluation Results

### Flickr8k Test (In-Domain Style Retrieval)

| Metric | Teacher (CLIP) | Student (Before) | Student (After) | Improvement |
| :--- | :---: | :---: | :---: | :---: |
| **I→T R@1** | 70.60 | 57.20 | **65.70** | **+8.50** |
| **T→I R@1** | 55.18 | 40.10 | **50.42** | **+10.32** |
| **I→T R@5** | 91.60 | 83.50 | **88.70** | **+5.20** |
| **T→I R@5** | 81.60 | 68.82 | **77.98** | **+9.16** |
| **I→T R@10** | 95.40 | 91.50 | **93.50** | **+2.00** |
| **T→I R@10** | 89.66 | 80.08 | **87.26** | **+7.18** |
| **rSum (max 600)** | 484.04 | 421.20 | **463.56** | **+42.36** |

### DOCCI Test (Out-of-Domain, Long Descriptions)

| Metric | Teacher (CLIP) | Student (Before) | Student (After) | Improvement |
| :--- | :---: | :---: | :---: | :---: |
| **I→T R@1** | 77.2 | 60.8 | **60.9** | +0.1 |
| **T→I R@1** | 74.2 | 58.5 | **61.0** | +2.5 |
| **I→T R@5** | 96.1 | 87.1 | **87.1** | 0.0 |
| **T→I R@5** | 94.9 | 86.7 | **88.2** | +1.5 |
| **I→T R@10** | 98.3 | 93.8 | **93.9** | +0.1 |
| **T→I R@10** | 97.7 | 92.9 | **94.2** | +1.3 |
| **rSum (max 600)** | 538.4 | 479.8 | **485.3** | **+5.5** |

*Note: On DOCCI (dense, out-of-domain captions), improvements are modest (+5.5 rSum) with a positive upward trend, which is expected given the limited 2.5-hour single-T4 compute budget.*

---

## 4. Quick Start (Inference)

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run via CLI
`inference.py` automatically downloads the distilled checkpoint from Hugging Face (`Davit22419/tinyclip-distilled`) and scores candidate captions against an image:

```bash
python inference.py \
  --image path/to/image.jpg \
  --texts "a dog running on the beach" "a cat sleeping on a sofa" "a person riding a bicycle"
```
