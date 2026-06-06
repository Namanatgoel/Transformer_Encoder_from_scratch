# Transformer Encoder from Scratch: Attention Analysis

## Overview
This repository is a self-contained educational project in deep learning and natural language processing (NLP). Its central goal is to build a Transformer-based encoder-classifier from scratch in PyTorch and apply it to the AG News topic classification benchmark. 

Beyond simply achieving good accuracy, the codebase is designed as an investigative toolkit. Every architectural choice—from the tokenizer to the attention mechanism—is made explicitly inspectable, ablatable, and visualizable to empirically demonstrate what each component does.

## Files in this Repository
* **`Transformer_Encoder_from_scratch.ipynb`**: The main Jupyter Notebook containing the full PyTorch implementation, training loops, visualizations, and ablation studies.
* **`Transformer_Code_Documentation.pdf`**: A comprehensive technical walkthrough of every design choice, library selection, and architectural decision made in the notebook.
* **`Transformer_Encoder_from_scratch_Report.pdf`**: A research report by Naman Goel analyzing the findings, attention heatmaps, and ablation results from the experiments.

## Key Features & Architecture
The model architecture and pipeline are built around an interpretability-first philosophy:

* **Five Types of Attention**: The code implements Scaled Dot-Product Attention, Single-Head Self-Attention, Multi-Head Attention, Causal (Masked) Self-Attention, and Cross-Attention.
* **Custom Tokenizer**: A hand-built tokenizer avoiding pre-built libraries to explicitly demonstrate how text becomes numbers, supporting both word-level and character-level modes.
* **Positional Encoding**: Implements the standard sinusoidal positional encoding, combined with a visualization matrix to show high-frequency local oscillations and low-frequency global order.
* **Pre-Norm Encoder Block**: Uses a modern Pre-Norm layer normalization style for more stable training gradients, alongside a GELU activation function in the Feed-Forward Network.
* **Masked Mean Pooling**: Produces a fixed-length classification vector by averaging all non-padding tokens, rather than relying on a single `[CLS]` token.

## Dataset
The experiments use a 500-sample subset of the **AG News** corpus, featuring four balanced categories: World, Sports, Business, and Sci/Tech. 
* A word-level tokenization scheme is utilized, producing a vocabulary of ~4,000-6,000 terms. 
* Sequences are right-padded and right-truncated to a maximum length of 32 tokens. 
* Truncation at 32 tokens is benign for this task, as the most class-distinctive content in news articles is typically front-loaded.

## Methodology & Key Findings
The notebook includes extensive ablation studies and interpretability visualizations:

* **The Necessity of Scaling**: Removing the $1/\\sqrt{d_k}$ scaling factor causes softmax outputs to saturate early, which concentrates attention on a single token, impedes learning, and degrades training dynamics.
* **Positional Sensitivity**: Removing Positional Encoding (PE) forces the model to fall back on a bag-of-words strategy. When evaluated on shuffled token sequences, the no-PE model maintains its accuracy, while the baseline model with PE drops, confirming that PE actively installs order sensitivity.
* **Head Specialization**: Distinct attention heads develop partially specialized functions, such as identity pass-through, content binding, global context aggregation, and attention sinking.
* **Failure Analysis**: Misclassifications generally occur on truncated or ambiguous examples and are reliably diagnosed by diffuse, uniform attention weights where the model fails to find a localized semantic signal.

## Requirements
To run the notebook, the following environment and libraries are required:
* `torch` and `torchvision` (PyTorch)
* `datasets` (Hugging Face)
* `numpy`
* `matplotlib` and `seaborn` (for attention heatmaps)

## Execution
Run `Transformer_Encoder_from_scratch.ipynb` in a Jupyter environment. The code is hardware-agnostic and will default to a CUDA GPU if available, or fall back to the CPU. Random seeds are strictly set to `42` to ensure full reproducibility of the data splits, weight initializations, and results.
