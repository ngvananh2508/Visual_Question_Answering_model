# Visual Question Answering (VQA) Model

A Visual Question Answering model that answers yes/no questions about images using ViT (Vision Transformer) and RoBERTa as feature extractors.

## Model Architecture

- **Visual Encoder**: ViT (Vision Transformer) - `google/vit-base-patch16-224`
- **Text Encoder**: RoBERTa - `roberta-base`
- **Task**: Binary classification (Yes/No questions)
- **Dataset**: VQA v2.0 (filtered for yes/no questions)

## Model Details
```
Input: Image + Question
  ↓
Visual Encoder (ViT) → 768-dim features
Text Encoder (RoBERTa) → 768-dim features
  ↓
Concatenate → 1536-dim
  ↓
Classification Head (FC layers)
  ↓
Output: Yes/No prediction
```
.
