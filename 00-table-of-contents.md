# The Bridges to AI: From First Model to Modern Transformers

## Table of Contents

### Stage 1 · Learning Setup

| Chapter | Topic | Learning goal |
|:--:|:--|:--|
| 01 | [Features, Labels, Parameters, and Predictions](chapters/01-features-labels-parameters-and-predictions.md) · [PDF](chapters/01-features-labels-parameters-and-predictions.pdf) | Predict rent from floor area, identify the learned numbers, and compare the estimate with actual rent. |
| 02 | [Supervised, Unsupervised, Self-Supervised, and Reinforcement Learning](chapters/02-four-types-of-machine-learning.md) · [PDF](chapters/02-four-types-of-machine-learning.pdf) | Use four music app tasks to explain where each kind of learning gets its feedback. |
| 03 | [Training, Validation, and Test Splits](chapters/03-training-validation-and-test-splits.md) · [PDF](chapters/03-training-validation-and-test-splits.pdf) | Split rental listings so the same apartment never appears on both sides of an evaluation. |
| 04 | [Linear Regression](chapters/04-linear-regression.md) · [PDF](chapters/04-linear-regression.pdf) | Derive the slope and intercept of the line that minimizes the sum of squared errors. |
| 05 | [The Training Loop](chapters/05-the-training-loop.md) · [PDF](chapters/05-the-training-loop.pdf) | Build a loop that predicts rent, measures error, and updates the line using derivatives. |

### Stage 2 · Losses

| Chapter | Topic | Learning goal |
|:--:|:--|:--|
| 06 | [Mean Squared Error (MSE), Mean Absolute Error (MAE), and Huber Loss](chapters/06-mse-mae-and-huber-loss.md) · [PDF](chapters/06-mse-mae-and-huber-loss.pdf) | Calculate how one extreme rent changes the prediction each loss favors. |
| 07 | [Sigmoid and Binary Cross-Entropy](chapters/07-sigmoid-and-binary-cross-entropy.md) · [PDF](chapters/07-sigmoid-and-binary-cross-entropy.pdf) | Turn a spam score into a probability and derive the penalty for a wrong prediction. |
| 08 | [Softmax and Categorical Cross-Entropy](chapters/08-softmax-and-categorical-cross-entropy.md) · [PDF](chapters/08-softmax-and-categorical-cross-entropy.pdf) | Convert three class scores into probabilities and calculate the loss for the correct class. |
| 09 | [Maximum Likelihood](chapters/09-maximum-likelihood.md) · [PDF](chapters/09-maximum-likelihood.pdf) | Derive regression and classification losses from probability models for their labels. |
| 10 | [Contrastive and Triplet Losses](chapters/10-contrastive-and-triplet-losses.md) · [PDF](chapters/10-contrastive-and-triplet-losses.pdf) | Compute both losses and show how each pulls matching photos closer together. |

### Stage 3 · Neural Networks

| Chapter | Topic | Learning goal |
|:--:|:--|:--|
| 11 | [The Perceptron and the Multilayer Perceptron (MLP)](chapters/11-the-perceptron-and-the-multilayer-perceptron.md) · [PDF](chapters/11-the-perceptron-and-the-multilayer-perceptron.pdf) | Build a network that detects when exactly one of two inputs is on, then prove why one unit fails. |
| 12 | [Activation Functions and Gates — ReLU, GELU, and SwiGLU](chapters/12-activation-functions-and-gates-relu-gelu-and-swiglu.md) · [PDF](chapters/12-activation-functions-and-gates-relu-gelu-and-swiglu.pdf) | Plot how each function transforms its inputs and calculate how it affects learning. |
| 13 | Backpropagation from Scratch | Trace an error backward through two layers and check each derivative numerically. |
| 14 | Initialization and Normalization | Measure how starting weights and normalization affect signals as they pass through many layers. |

### Stage 4 · Generalization

| Chapter | Topic | Learning goal |
|:--:|:--|:--|
| 15 | Underfitting and Overfitting | Read training and validation curves to decide whether a model needs more or less flexibility. |
| 16 | Bias and Variance | Fit models to repeated samples and separate systematic error, sample variation, and noise. |
| 17 | L1, L2, and Weight Decay | Derive how each method shrinks weights and identify when L2 and weight decay differ. |
| 18 | Dropout, Early Stopping, and Data Augmentation | Test three ways to improve performance on new images while holding the data split fixed. |
| 19 | Cross-Validation and Evaluation Metrics | Compare fraud detectors across data splits and weigh missed fraud against false alarms. |
| 20 | Double Descent and Grokking | Distinguish a second drop in test error as models grow from a late improvement during training. |

### Stage 5 · Transformers

| Chapter | Topic | Learning goal |
|:--:|:--|:--|
| 21 | Tokenization and Embeddings | Split text into units called tokens, assign each an ID, and look up its learned vector. |
| 22 | Scaled Dot-Product Attention | Derive the scale factor and compute a weighted average of word vectors by hand. |
| 23 | Self-Attention, Cross-Attention, and Causal Masking | Trace which words a translator can use and block access to future words in its output. |
| 24 | Multi-Head Attention and Positional Encoding | Combine several attention patterns and test how the model recognizes word order. |
| 25 | The Transformer Block | Assemble attention, a small neural network, shortcuts, and normalization into a reusable layer. |
| 26 | Build a Tiny Generative Pretrained Transformer (GPT) | Train a small transformer to predict the next character and generate text one character at a time. |

### Stage 6 · Modern AI

| Chapter | Topic | Learning goal |
|:--:|:--|:--|
| 27 | Pretraining and Scaling Laws | Fit a curve to small training runs and test how well it predicts the benefit of more computation. |
| 28 | Fine-Tuning and Low-Rank Adaptation (LoRA) | Compare updating every weight with training two small matrices for each selected layer. |
| 29 | Reinforcement Learning from Human Feedback (RLHF) and Direct Preference Optimization (DPO) | Compare training a reward model with learning directly from pairs of ranked answers. |
| 30 | Reasoning Models and Reinforcement Learning with Verifiable Rewards | Reward answers that pass an arithmetic checker and test the model on unseen problems. |
| 31 | Retrieval-Augmented Generation (RAG) | Build a system that finds relevant passages, answers a question, and cites its evidence. |
| 32 | Mixture of Experts, Quantization, and Distillation | Compare routing inputs to specialists, using fewer bits per weight, and teaching a smaller model. |
| 33 | Diffusion and Multimodal Models | Train a model to remove noise from images and explore how text can guide image generation. |
| 34 | Interpretability | Change the activity of a model component and measure its effect on a specific prediction. |
