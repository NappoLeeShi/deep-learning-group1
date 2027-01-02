# LAB_1_PLAN.md — Lab 1: FashionMNIST MLP from Scratch Plan

- **Motivation/Background**: Define the structured plan for Lab 1 to build and evaluate an MLP classifier from scratch on FashionMNIST.
- **Purpose**: Document the problem definition, inputs, outputs, EDA steps, train/validation split, from-scratch MLP requirements, experimentation loop, and final test demo for Lab 1.
- **Overview Pipeline**: EDA → Stratified Train/Val Split → MLP from Scratch Implementation → Baseline & Iterative Experimentation → Best Model Test Demo & Confusion Matrix.
- **Detailed Plan**: Overview: ML Pipeline; §1 Problem Definition; §2 Input & Output; §3 Suggested EDA Steps; §4 Train/Validation Split; §5 MLP Implementation from Scratch; §6 Training, Evaluation & Experimentation Loop; §7 Final Test Demo & Evaluation.
- **References**: [`.agents/rules/MD_CONVENTION.md`](../.agents/rules/MD_CONVENTION.md), [`src/lab/lab_1/`](../src/lab/lab_1/), [`01_fashionmnist_eda.ipynb`](../src/lab/lab_1/notebooks/01_fashionmnist_eda.ipynb).
- **Created**: 2026-12-19T23:17:00+07:00
- **Last Updated**: 2026-12-20T15:30:00+07:00

[STATUS: DRAFT]

---

## Overview: ML Pipeline

```mermaid
flowchart TD
    DS["FashionMNIST Dataset: 60,000 training + 10,000 test images"] --> EDA["EDA & Data Preparation"]
    EDA --> DSP["Data Splitting: Training and Validation Set"]
    DSP --> MLP["MLP Training & Experimentation"]
    MLP --> ERR["Error Analysis"]
    ERR --> HYP["Propose Hypothesis"]
    HYP --> MLP
    MLP --> BMS["Best Model Selection"]
    BMS --> FTE["Final Test Evaluation"]
```

> **Proof:** Used Gemini to discuss with the plan, verified by team.

---

## 1. Problem Definition

Build a Multi-Layer Perceptron (MLP) model from scratch for classifying 10 different types of clothing and accessories using the FashionMNIST dataset.

---

## 2. Input & Output

- **Input**: FashionMNIST dataset (from Kaggle or `torchvision`), pre-split into 60k training samples and 10k testing samples.
- **Output**: MLP model from scratch with the best hyperparameters, including a demo on the test set.

---

## 3. Suggested EDA Steps

For Lab 1, EDA is restricted to the official training set. Validation and test data are used only for pipeline verification and reserved evaluation, respectively. Reusable implementations live in [`src/lab/lab_1/src/data/fashion_mnist.py`](../src/lab/lab_1/src/data/fashion_mnist.py) and [`src/lab/lab_1/src/visualization.py`](../src/lab/lab_1/src/visualization.py); the notebook imports and calls these functions.

### 3.1 Data Overview
- Dataset structure and dimensions
- Data types and pixel range
- Missing values and duplicate samples
- Class label mapping

### 3.2 Univariate Analysis
- Class distribution
- Pixel intensity distribution
- Image visualization by class
- Statistical pixel characteristics:
  - Brightness distribution
  - Contrast distribution
  - Pixel sparsity
  - Class-wise statistical comparison

### 3.3 Multivariate Analysis
- Flattened image representation (784D)
- PCA visualization (2D)
- Explained variance analysis
- t-SNE visualization (2D)
- Class overlap and cluster observations

---

## 4. Train/Validation Split

- After EDA, split the official 60,000-image training set into 48,000 `train` and 12,000 `val` samples using a stratified 80/20 split with `random_state=42`.

---

## 5. MLP Implementation from Scratch

- Implement the MLP using a class-based structure:
  - `__init__`: hyperparameters passed at initialization *(specific hyperparameters TBD)*
  - `forward`: forward pass mechanism
  - `backward`: backward pass mechanism
  - `train`: training mechanism
- Epoch-based training requirements (not just `print` statements):
  - Logging mechanism every N epochs
  - Cross-entropy loss optimization plot
  - Model checkpointing

---

## 6. Training, Evaluation & Experimentation Loop

1. Train on the `train` split and evaluate on the `val` split (without updating weights during validation).
2. First, train and evaluate a **baseline model** (using default hyperparameters).
3. Perform **error analysis** to form hypotheses for designing subsequent experiments (how to adjust hyperparameters) and verify whether results change or improve.
4. Repeat this step iteratively to select the best model.
5. **Evaluation metrics**:
   - Accuracy (since the dataset classes are balanced in this lab)
   - Cross-entropy loss on `train` and `val`

> **Note:** Two team members are suggested to work on this step.

---

## 7. Final Test Demo & Evaluation

- Select the best model from the experimentation loop.
- Run a demo on the test set.
- Evaluate using **accuracy** and visualize the **confusion matrix**.
