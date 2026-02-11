# Artwork Style/Period Classifier using CLIP ViT-B/32


## Project Overview

This project investigates the applicability of a pre-trained multimodal **CLIP ViT-B/32** model for the task of artistic style classification. Given an input image of a painting, the system predicts one of ten predefined artistic styles based solely on visual information.

Two training strategies are evaluated:

- **Classifier head** 
- **Partial fine-tuning** (last Vision Transformer block + classifier head)

Additionally, the project demonstrates a **zero-shot content prediction** using CLIP text embeddings to estimate the visual motif (e.g., portrait, landscape), without formal quantitative evaluation.

---

## Motivation

Artistic styles often share visual and thematic similarities, making automatic classification a challenging task. Traditional models trained from scratch on just visual datasets may struggle to generalize across stylistic variations.

This project explores:

- How well a large-scale pre-trained multimodal model (CLIP) transfers to artistic domains
- The effect of different training strategies on classification performance


---

## Supported Styles

The classifier predicts one of the following **10 artistic styles/periods**:

- Baroque  
- Cubism  
- Impressionism  
- Minimalism  
- Pop Art  
- Realism  
- Romanticism  
- Symbolism  
- Pointillism  
- Early Renaissance  

---

## Dataset

- **Source:** WikiArt dataset (Hugging Face)
- Images filtered to selected styles
- Total filtered dataset size: 46 539 images  
  - Train: 37 231  
  - Test: 9 308  

Images are resized to 224×224 pixels using CLIP preprocessing.

No additional metadata is used — classification is purely visual.

---

## Model Architecture

### Backbone

- CLIP **ViT-B/32** visual encoder
- 512-dimensional visual embedding
- Pre-trained on large-scale image-text pairs

### Classification Head

A linear classification layer is added on top of the 512-dimensional embedding to map features to the 10 artistic styles.

### Training Objective

- Multi-class classification
- Loss function: **CrossEntropyLoss**
- Optimizer: **AdamW**
- Evaluation metrics:
  - Accuracy
  - Macro F1-score
  - Top-3 accuracy

---

## Training Strategies

### 1. Classifier head

- All CLIP visual encoder parameters are frozen
- Only the classifier head is trained
- Provides stable training and strong baseline performance

### 2️. Last Vision Transformer block + classifier head (Partial Fine-Tuning)

- The last Vision Transformer block is unfrozen
- Two parameter groups with different learning rates:
  - Classifier head → higher learning rate
  - CLIP encoder → lower learning rate
- Allows better adaptation to stylistic nuances

Automatic Mixed Precision (AMP) is used for efficient GPU utilization.

The best model is selected based on test accuracy.

---

## Zero-Shot Content Prediction

The project includes an optional feature demonstrating CLIP's multimodal capability:

- A predefined set of textual prompts (e.g., "a portrait painting", "a landscape painting")
- Image embedding is compared with text embeddings using cosine similarity
- The most similar content label is returned

This feature serves as a demonstration and is **not formally evaluated**.

---

## Project Structure

```
├── gradio/
├── artifacts/   # not included in the repository
├── src/
│   ├── app.py
│   ├── config.py
│   ├── data.py
│   ├── eval.py
│   ├── model.py
│   ├── train_finetune.py
│   ├── train_frozen.py
├── README.md
└── requirements.txt
```

---

## Installation

### 1. Create and activate a conda environment

```bash
conda create -n art-style-clf python=3.10
conda activate art-style-clf
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

### Train classifier head

```bash
python src/train_frozen.py
```

### Train last Vision Transformer block + classifier head

```bash
python src/train_finetune.py
```

### Evaluate model

```bash
python src/eval.py
```

### Run Gradio app

```bash
python src/app.py
```

---

## Limitations

- Artistic styles can visually overlap (e.g., Impressionism vs. Pointillism).
- Classification is based solely on visual features, without historical or contextual metadata.
- Dataset imbalance may affect recall for certain styles.
- Zero-shot content prediction is not quantitatively validated.



---

## References

- Radford, A., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision.* ICML.
- WikiArt dataset (Hugging Face): https://huggingface.co/datasets/huggan/wikiart


