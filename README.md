# Large Language Models - GPT Implementation and Instruction Fine-tuning

This repository contains a comprehensive implementation of a GPT (Generative Pre-trained Transformer) model from scratch, including tokenization, model architecture, and instruction fine-tuning.

## Overview

This project demonstrates the complete pipeline for building and fine-tuning large language models:

- **Tokenization**: Text preprocessing and token creation
- **GPT Architecture**: Building transformer blocks with attention mechanisms
- **Model Training**: Implementing the full GPT model from scratch
- **Pretrained Weights**: Loading and working with pretrained model weights
- **Instruction Fine-tuning**: Adapting the model for specific tasks

## Features

### Tokenization
- Text preprocessing using regular expressions
- Token ID creation and vocabulary management
- Byte Pair Encoding (BPE) implementation
- Support for GPT-2, GPT-3, and GPT-4 tokenizers via `tiktoken`

### Model Architecture
- **Token Embeddings**: Converting tokens to dense vector representations
- **Positional Embeddings**: Encoding word positions in sequences
- **Self-Attention Mechanism**: Scaled dot-product attention with causal masking
- **Multi-Head Attention**: Parallel attention heads for richer representations
- **Feed-Forward Networks**: GELU-activated neural networks
- **Layer Normalization**: Stabilizing training with normalization layers
- **Shortcut Connections**: Residual connections for gradient flow

### GPT Model Components
- Transformer blocks with attention and feed-forward layers
- Causal attention masking for autoregressive generation
- Dropout regularization
- Configurable model parameters (vocab size, context length, embedding dimensions, etc.)

## Model Configuration

The notebook includes configurations for GPT models with various sizes:
- **GPT-124M**: Smaller model for educational purposes
- Configurable parameters:
  - Vocabulary size: 50,257 (GPT-2)
  - Context length: 1,024 tokens
  - Embedding dimension: 768
  - Number of attention heads: 12
  - Number of layers: 12
  - Dropout rate: 0.1

## Requirements

- Python 3.x
- PyTorch
- tiktoken
- numpy
- matplotlib (for visualizations)

## Usage

1. Clone the repository:
```bash
git clone https://github.com/Sallapalli-Prajwal/LLM.git
cd LLM
```

2. Install dependencies:
```bash
pip install torch tiktoken numpy matplotlib
```

3. Open the Jupyter notebook:
```bash
jupyter notebook "Loading pretrained weights instruction finetuning.ipynb"
```

## Project Structure

- `Loading pretrained weights instruction finetuning.ipynb`: Main notebook containing all implementation code

## Key Concepts Covered

1. **Text Tokenization**: Converting raw text into numerical tokens
2. **Embeddings**: Creating dense vector representations of tokens
3. **Attention Mechanisms**: Understanding how models focus on relevant parts of input
4. **Transformer Architecture**: Building blocks of modern LLMs
5. **Model Training**: Forward and backward passes, loss computation
6. **Fine-tuning**: Adapting pretrained models for specific tasks

## Educational Purpose

This repository is designed for educational purposes to understand:
- How large language models work internally
- The mathematics behind attention mechanisms
- Implementation details of transformer architectures
- The process of fine-tuning pretrained models

## License

This project is for educational purposes.

## Author

Sallapalli Prajwal

## Repository

[GitHub Repository](https://github.com/Sallapalli-Prajwal/LLM.git)
