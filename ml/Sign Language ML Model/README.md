# ASL Sign Classifier (CNN)

A simple convolutional neural network that classifies American Sign Language (ASL) hand signs from images, built with TensorFlow/Keras.

## Overview

This notebook trains an image classifier on a subset of the [American Sign Language (ASL) dataset](https://www.kaggle.com/datasets/krishnapaanchajanya/american-sign-language-asl) from Kaggle. It loads images from the `dataAT` folder (27 classes), builds a small CNN, trains it, and evaluates accuracy on a held-out test split.

## Requirements

```bash
pip install tensorflow pandas numpy kagglehub
```

A Kaggle account/API access is required for `kagglehub` to download the dataset (or it will use a cached copy if running in Google Colab).

## Pipeline

1. **Download data** — `kagglehub.dataset_download(...)` pulls the ASL dataset locally.
2. **Locate images** — Points to the `dataAT` subfolder, which contains one directory per class (27 classes total, e.g. individual letter signs).
3. **Load & preprocess**
   - `image_dataset_from_directory` loads images at `224x224`, batch size `32`, shuffled with a fixed seed.
   - Pixel values are normalized from `[0, 255]` to `[0, 1]`.
4. **Train/test split** — 70% of batches for training, 30% for testing (no separate validation set is currently used).
5. **Model architecture**

   | Layer | Details |
   |---|---|
   | Conv2D | 64 filters, 3x3, ReLU |
   | MaxPooling2D | 2x2 |
   | Conv2D | 32 filters, 3x3, ReLU |
   | MaxPooling2D | 2x2 |
   | Flatten | — |
   | Dense | 27 units, softmax (one per class) |

6. **Compile & train**
   - Optimizer: `adam`
   - Loss: `SparseCategoricalCrossentropy` (labels are integer class indices, not one-hot)
   - Metric: `accuracy`
   - Trained for `5` epochs.
7. **Evaluate** — `model.evaluate(test_data)` reports loss and accuracy on the held-out test set.

## Usage

Run the notebook cells top to bottom in order. Each cell depends on variables created in the previous ones (`path` → `base_dir` → `data` → `train_data`/`test_data` → `model`).

## Notes / Possible Improvements

- No validation set is used during training, so overfitting can't be monitored epoch-by-epoch. Consider adding a `val_data` split.
- Only 5 epochs are used as a starting point — accuracy should be checked and epochs increased (ideally with early stopping) if the model hasn't converged.
- The model architecture is intentionally small/simple; deeper networks or transfer learning (e.g. MobileNet, EfficientNet) could improve accuracy for a 27-class classification problem.
- Currently only the `dataAT` subset of the full dataset is used — the dataset also contains `dataCE` and `data` folders that aren't included in this pipeline.
