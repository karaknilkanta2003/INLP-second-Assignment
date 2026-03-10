# Assignment 2: Word Embeddings and POS Tagging
## Introduction to NLP – Spring '26

**Author:** NILKANTA KARAK  
**Roll Number:** 2025201031  
**Deadline:** March 5, 2026, 11:59pm

This repository contains the implementation of Assignment 2, which focuses on training word embeddings and building a POS tagger using Multi-Layer Perceptron.

## Project Structure

```
2025201031_A2/
│
├── embeddings/                 # Generated embedding files
│   ├── svd.pt                  # SVD embeddings (generated after Step 1)
│   └── skipgram.pt             # Word2Vec embeddings (generated after Step 2)
│
├── svd_embeddings.py           # Section 1.1: SVD implementation
├── word2vec.py                 # Section 1.2: Word2Vec implementation
├── embedding_analysis.py       # Section 2: Analogy and bias tests
├── pos_tagger.py               # Section 3: POS tagger implementation
│
├── README.md                   # This file
└── report.pdf                  # Analysis and results report (compile from report.tex)
```

## Quick Start - Sequential Execution

**Total estimated time: 1-2 hours**

Run these commands in order:

```bash
# Step 1: Train SVD embeddings (~5-15 minutes)
python svd_embeddings.py

# Step 2: Train Word2Vec embeddings (~15-30 minutes)
python word2vec.py

# Step 3: Run embedding analysis (~5-10 minutes, downloads GloVe on first run)
python embedding_analysis.py

# Step 4: Train POS tagger with all embeddings (~30-60 minutes)
python pos_tagger.py
```

**Note:** First run of Step 3 will download GloVe embeddings (~380MB), subsequent runs will use cached version.

## Table of Contents
- [Overview](#overview)
- [Requirements](#requirements)
- [Installation](#installation)
- [Detailed Usage](#detailed-usage)
- [Hyperparameters](#hyperparameters)
- [Expected Outputs](#expected-outputs)
- [Troubleshooting](#troubleshooting)

## Overview

This assignment consists of three main sections:

1. **Section 1: Training Word Embeddings**
   - 1.1: SVD-based embeddings using co-occurrence matrix
   - 1.2: Word2Vec with Skip-gram and negative sampling

2. **Section 2: Embedding Analysis**
   - Task 1: Analogy tests (semantic capability)
   - Task 2: Bias check (ethical capability)

3. **Section 3: POS Tagging with MLP**
   - MLP-based POS tagger using sliding window approach
   - Training with three embedding types: SVD, Word2Vec, and Pre-trained (GloVe)

## Requirements

- Python 3.8 or higher
- PyTorch 1.10 or higher
- NLTK 3.6 or higher
- NumPy
- SciPy
- scikit-learn
- gensim
- matplotlib
- seaborn
- tqdm

## Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd <project_directory>
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On Linux/Mac
   source venv/bin/activate
   ```

3. **Install required packages:**
   ```bash
   pip install torch numpy scipy scikit-learn nltk gensim matplotlib seaborn tqdm
   ```

4. **Download NLTK data:**
   ```python
   python -c "import nltk; nltk.download('brown'); nltk.download('universal_tagset')"
   ```

## Detailed Usage

### Step 1: Train SVD Embeddings

```bash
python svd_embeddings.py
```

**What it does:**
- Loads the Brown corpus from NLTK
- Builds a co-occurrence matrix with context window of 5
- Applies Positive PMI (PPMI) weighting
- Performs Singular Value Decomposition (SVD)
- Saves embeddings to `embeddings/svd.pt`

**Expected runtime:** 5-15 minutes (depending on hardware)

**Output:**
- `embeddings/svd.pt` - Saved embeddings with vocabulary

### Step 2: Train Word2Vec Embeddings

```bash
python word2vec.py
```

**What it does:**
- Loads the Brown corpus from NLTK
- Implements Skip-gram model with negative sampling
- Trains for 5 epochs with batch size 512
- Saves embeddings to `embeddings/skipgram.pt`

**Expected runtime:** 15-30 minutes (depending on hardware and GPU availability)

**Output:**
- `embeddings/skipgram.pt` - Saved embeddings with vocabulary

**Note:** This script will automatically use GPU if available (CUDA). Training will be significantly faster on GPU.

### Step 3: Run Embedding Analysis

```bash
python embedding_analysis.py
```

**What it does:**
- Performs analogy tests on all three embedding types (SVD, Word2Vec, Pre-trained)
  - Paris : France :: Delhi : ?
  - King : Man :: Queen : ?
  - Swim : Swimming :: Run : ?
- Performs bias check on pre-trained embeddings (GloVe)
  - Measures associations between professions and gender

**Expected runtime:** 5-10 minutes (first run will download GloVe embeddings ~380MB)

**Output:**
- Console output with analogy results and bias scores
- Results to be included in report.pdf

### Step 4: Train POS Tagger

```bash
python pos_tagger.py
```

**What it does:**
- Loads Brown corpus with universal POS tagset
- Splits data into train (80%), validation (10%), test (10%)
- Trains MLP POS tagger with three embedding types:
  1. SVD embeddings
  2. Word2Vec embeddings
  3. Pre-trained GloVe embeddings
- Evaluates each model on test set
- Generates confusion matrices and error analysis

**Expected runtime:** 30-60 minutes (depending on hardware and GPU availability)

**Output:**
- `best_model_svd.pt` - Best SVD model checkpoint
- `best_model_word2vec.pt` - Best Word2Vec model checkpoint
- `best_model_pretrained.pt` - Best pre-trained model checkpoint
- `confusion_matrix_svd.png` - Confusion matrix for SVD embeddings
- `confusion_matrix_word2vec.png` - Confusion matrix for Word2Vec embeddings
- `confusion_matrix_pretrained.png` - Confusion matrix for pre-trained embeddings
- Console output with accuracy, macro-F1 scores, and error examples

## Hyperparameters

### SVD Embeddings (svd_embeddings.py)
- **Context window size:** 5 (words on each side)
- **Embedding dimension:** 300
- **Minimum word count:** 5
- **Use PPMI:** True
- **Justification:** Window size of 5 captures sufficient context without introducing noise. PPMI weighting reduces bias toward frequent words.

### Word2Vec (word2vec.py)
- **Model:** Skip-gram with negative sampling
- **Embedding dimension:** 300
- **Context window:** 5
- **Negative samples:** 10
- **Learning rate:** 0.001
- **Epochs:** 5
- **Batch size:** 512
- **Subsample threshold:** 1e-5
- **Minimum word count:** 5
- **Justification:** Skip-gram performs better on smaller datasets. 10 negative samples provide good balance between efficiency and quality. Adam optimizer with lr=0.001 ensures stable convergence.

### MLP POS Tagger (pos_tagger.py)
- **Context window size:** 2 (total input = 5 words)
- **Hidden layer 1:** 256 neurons
- **Hidden layer 2:** 128 neurons
- **Learning rate:** 0.001
- **Epochs:** 5
- **Batch size:** 128
- **Dropout:** 0.3
- **Freeze embeddings:** False (allow fine-tuning)
- **Justification:** Two hidden layers capture complex patterns. Dropout prevents overfitting. Fine-tuning embeddings adapts them to POS tagging task. 5 epochs ensure proper convergence.

## Expected Outputs

### Embedding Files
- `embeddings/svd.pt` (~50-100 MB)
- `embeddings/skipgram.pt` (~50-100 MB)

**Note:** Pre-trained GloVe embeddings will be downloaded automatically by gensim (~380 MB) and cached.

### POS Tagger Results

Expected performance (approximate):
- **SVD embeddings:** Accuracy ~85-90%, Macro-F1 ~0.80-0.85
- **Word2Vec embeddings:** Accuracy ~88-92%, Macro-F1 ~0.83-0.88
- **Pre-trained embeddings:** Accuracy ~92-95%, Macro-F1 ~0.90-0.93

### Generated Files
- Model checkpoints (`.pt` files)
- Confusion matrices (`.png` files)
- Console logs with detailed results

## Troubleshooting

### Common Issues

1. **NLTK Data Not Found**
   ```
   Error: Resource 'corpora/brown' not found
   ```
   **Solution:** Run the NLTK download commands:
   ```python
   python -c "import nltk; nltk.download('brown'); nltk.download('universal_tagset')"
   ```

2. **Out of Memory Error**
   ```
   RuntimeError: CUDA out of memory
   ```
   **Solution:** Reduce batch size in the scripts or train on CPU:
   - In `word2vec.py`: Change `BATCH_SIZE = 256` (or lower)
   - In `pos_tagger.py`: Change `BATCH_SIZE = 64` (or lower)

3. **Slow Training**
   - **Solution:** 
     - Use GPU if available (install `torch` with CUDA support)
     - Reduce number of epochs for testing
     - Use smaller embedding dimensions

4. **GloVe Download Issues**
   ```
   Error downloading GloVe embeddings
   ```
   **Solution:** 
   - Check internet connection
   - Manually download from: https://nlp.stanford.edu/data/glove.6B.zip
   - Extract and load using gensim

5. **Import Errors**
   ```
   ModuleNotFoundError: No module named 'X'
   ```
   **Solution:** Ensure all dependencies are installed:
   ```bash
   pip install torch numpy scipy scikit-learn nltk gensim matplotlib seaborn tqdm
   ```

### Performance Tips

1. **Use GPU for faster training:**
   ```bash
   # Install PyTorch with CUDA (check compatible version)
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

2. **Reduce dataset size for debugging:**
   - Modify training scripts to use subset of data
   - Example: `sentences = sentences[:10000]`

3. **Save intermediate results:**
   - All embeddings are automatically saved
   - Model checkpoints are saved during training

## Report Requirements

The `report.pdf` should include:

1. **Section 1: Word Embeddings**
   - Hyperparameter choices and justifications
   - Training details and convergence

2. **Section 2: Embedding Analysis**
   - Analogy test results (top 5 predictions for each analogy)
   - Bias check results with interpretation

3. **Section 3: POS Tagging**
   - Model architecture details
   - Training hyperparameters
   - Test set results (Accuracy and Macro-F1) for all three embeddings
   - Confusion matrix for best model
   - Error analysis with 3-5 examples

4. **Section 4: Analysis**
   - Comparison of embedding types
   - Discussion of results
   - Insights and observations



## Author

**Name:** NILKANTA KARAK  
**Roll Number:** 2025201031  
**Course:** Introduction to NLP – Spring '26  
**Assignment:** 2  