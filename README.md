# AI-model-for-skin-cancer

A small Keras CNN that classifies skin lesion images as benign or malignant. Learning project, not a medical tool.

## Dataset

The dataset is not included in this repository. Any benign/malignant skin lesion image dataset works (for example the ISIC archive). Expected layout:

```
data/
  train/benign/  train/malignant/
  test/benign/   test/malignant/
```

## Run

```
pip install -r requirements.txt
python skin_cancer.py --train-dir data/train --test-dir data/test
```

Prints accuracy, precision, recall and the confusion matrix on the held-out test set.

## How it works

Images are resized to 60x60 RGB, then a small Conv2D network (32 and 64 filters, a 1000-unit dense layer, sigmoid output) is trained with binary cross-entropy for 10 epochs. Metrics are computed on the separate test set only.
