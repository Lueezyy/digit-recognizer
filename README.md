# Digit Recognizer

## Overview
This project uses the Kaggle Digit Recognizer dataset (MNIST) to classify handwritten digit images (0-9)

## Data
- Source: https://www.kaggle.com/competitions/digit-recognizer
- Size: 42,000 rows in train, 28,000 rows in test, 784 feature columns (28x28 pixel grid)
- Target variable: `label` (digit 0-9)

## Approach
1. **Data cleaning**: Normalized pixel values from 0-255 to 0-1.
2. **Feature Engineering**: Reshaped into 28x28x1 image tensors for the CNN.
3. **Model**: Neural Network (PyTorch), 2 convolutional blocks (Conv2d, ReLU, 
BatchNorm, MaxPool, 32 then 64 channels) followed by layers (3136, 128, 10) with 
dropout. Trained with Adam optimizer and CrossEntropyLoss, 10 epochs.

## Results
- Cross-validation mean accuracy: 0.9877
- Kaggle Leaderboard score: 0.9878

## What to improve next
- Add data augmentation (rotations, shifts, zooms)
- Add learning rate scheduling
- Use ensemble of 5-fold cross-validation models
- Tune hyperparameters (batch size, dropout rate, learning rate)

## Dependencies
- Python 3.13.1
- pandas 3.0.5
- scikit-learn 1.9.0
- torch 2.13.0+cu126
- numpy 2.5.1
- matplotlib 3.11.1

```bash
pip install pandas==3.0.5 torch==2.13.0 scikit-learn==1.9.0 numpy==2.5.1 matplotlib==3.11.1
```