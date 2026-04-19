# Question 2: Disentangled Representation Learning

## Directory Structure
- `train.py`: Contains the baseline Auto-encoder architecture and the training loop using the Swapping Trick.
- `eval.py`: Contains the implementation of our proposed improvement (Orthogonality + Consistency constraints) and the evaluation logic to compare models.
- `configs/`: (Reserved for future hyperparameter YAML/JSON configurations).
- `results/`: Contains the saved model `.pth` checkpoints and the final `improvement_comparison.png` bar chart.

## How to Reproduce
Because training a massive speaker model on Kaggle is computationally prohibitive, this repository uses a "Justified Reduced Reproduction" strategy. We simulate the entangled embeddings dynamically to focus compute power entirely on the Disentangler Auto-encoder.

1. **Train the Baseline:**
   Run `python train.py`. This will train the baseline architecture from Nam et al. for 50 epochs and save the checkpoint.
2. **Train the Improvement and Evaluate:**
   Run `python eval.py`. This script will train our improved explicitly-constrained model for 50 epochs, load the baseline model, and test both against 500 heavily mismatched synthetic speaker pairs using Cosine Similarity. 

## Checkpoints
- The baseline results correspond to `results/baseline_disentangler.pth` (Epoch 50).
- The improved results correspond to `results/improved_disentangler.pth` (Epoch 50).