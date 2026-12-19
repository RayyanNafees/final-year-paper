# Results (3 features: Loudness, Sharpness, Roughness)

Four models (Logistic / Softmax Regression, SVM, LSTM and 1D-CNN) were trained and tested separately on all four
dataset cases from `data/`, with the same pipeline for every model:

- **Split:** 70 / 15 / 15 stratified train / validation / test split, seed 42.
- **Preprocessing:** log10 of Roughness, then z-score scaling fitted on the training part only.
- **Test set size:** 450 windows for OpenSource (150 per class) and 300 for TwoWheeler (150 per class).

Reproduce with:

```
uv run train.py --out-dir charts        # trains all 16 runs, writes charts/metrics.json + panel images
uv run plot_results.py --out-dir charts # one confusion matrix per run + accuracy bar charts
uv run plot_accuracy.py                 # charts/accuracy_comparison.png
```

All seeds are fixed, so every run gives exactly the same numbers.

## 1. Test accuracy

| Model | OpenSource – without noise | OpenSource – with noise | TwoWheeler – without noise | TwoWheeler – with noise |
|---|---|---|---|---|
| Logistic / Softmax Reg. | 100.00% | 95.33% | 99.33% | 93.33% |
| SVM (RBF) | 100.00% | 96.00% | 99.00% | 98.67% |
| **LSTM** | 100.00% | **96.67%** | 99.33% | **99.67%** |
| 1D-CNN | 100.00% | **96.67%** | **99.67%** | **99.67%** |

![Accuracy comparison](../charts/accuracy_comparison.png)

| OpenSource | Two-Wheeler |
|---|---|
| ![OpenSource](../charts/figures/accuracy_opensource.png) | ![Two-Wheeler](../charts/figures/accuracy_twowheeler.png) |

## 2. All metrics (test set, macro-averaged)

| Model | Case | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic / Softmax Reg. | OpenSource – without noise | 100.00% | 100.00% | 100.00% | 100.00% |
| | OpenSource – with noise | 95.33% | 95.37% | 95.33% | 95.33% |
| | TwoWheeler – without noise | 99.33% | 99.33% | 99.33% | 99.33% |
| | TwoWheeler – with noise | 93.33% | 93.83% | 93.33% | 93.31% |
| SVM (RBF) | OpenSource – without noise | 100.00% | 100.00% | 100.00% | 100.00% |
| | OpenSource – with noise | 96.00% | 96.19% | 96.00% | 95.99% |
| | TwoWheeler – without noise | 99.00% | 99.02% | 99.00% | 99.00% |
| | TwoWheeler – with noise | 98.67% | 98.67% | 98.67% | 98.67% |
| LSTM | OpenSource – without noise | 100.00% | 100.00% | 100.00% | 100.00% |
| | OpenSource – with noise | 96.67% | 96.73% | 96.67% | 96.66% |
| | TwoWheeler – without noise | 99.33% | 99.34% | 99.33% | 99.33% |
| | TwoWheeler – with noise | 99.67% | 99.67% | 99.67% | 99.67% |
| 1D-CNN | OpenSource – without noise | 100.00% | 100.00% | 100.00% | 100.00% |
| | OpenSource – with noise | 96.67% | 96.78% | 96.67% | 96.66% |
| | TwoWheeler – without noise | 99.67% | 99.67% | 99.67% | 99.67% |
| | TwoWheeler – with noise | 99.67% | 99.67% | 99.67% | 99.67% |

## 3. Confusion matrices (rows = actual, columns = predicted)

OpenSource class order: Healthy, Faulty, Heavy Load. TwoWheeler class order: Healthy, Faulty.

| Model | OS – without noise | OS – with noise | TW – without noise | TW – with noise |
|---|---|---|---|---|
| Logistic / Softmax | [[150,0,0],[0,150,0],[0,0,150]] | [[137,0,13],[0,150,0],[8,0,142]] | [[149,1],[1,149]] | [[148,2],[18,132]] |
| SVM (RBF) | [[150,0,0],[0,150,0],[0,0,150]] | [[135,0,15],[0,150,0],[3,0,147]] | [[150,0],[3,147]] | [[148,2],[2,148]] |
| LSTM | [[150,0,0],[0,150,0],[0,0,150]] | [[139,0,11],[0,150,0],[4,0,146]] | [[150,0],[2,148]] | [[150,0],[1,149]] |
| 1D-CNN | [[150,0,0],[0,150,0],[0,0,150]] | [[138,0,12],[0,150,0],[3,0,147]] | [[150,0],[1,149]] | [[150,0],[1,149]] |

LSTM confusion matrices:

| | Without noise | With noise |
|---|---|---|
| OpenSource | ![](../charts/figures/confusion/lstm__opensource__clean.png) | ![](../charts/figures/confusion/lstm__opensource__noisy.png) |
| Two-Wheeler | ![](../charts/figures/confusion/lstm__twowheeler__clean.png) | ![](../charts/figures/confusion/lstm__twowheeler__noisy.png) |

All 16 single matrices (`<model>__<dataset>__<clean|noisy>.png`) are in `charts/figures/confusion/`. Each model
also has a 4-panel image in `charts/<model>_confusion_matrices.png` and its loss curves in
`charts/<model>_loss_curves.png`.

## 4. Observations

- **Without noise:** every model scores 100% on OpenSource. On TwoWheeler, accuracy is 99.0–99.67%. The few errors
  are all faulty windows predicted as healthy (the LSTM misses 2 of 150).
- **With noise, OpenSource:** accuracy is 95.3–96.7%. Every error is a Healthy ↔ Heavy Load mix-up, and Faulty is
  never confused with any other class. The LSTM and the 1D-CNN tie for best at 96.67% (15 errors each). The LSTM
  misses fewer healthy windows (11 against 12) but more heavy-load windows (4 against 3).
- **With noise, TwoWheeler:** the LSTM and the 1D-CNN hold at 99.67% (1 faulty window missed), and the SVM reaches
  98.67%. Logistic regression drops to 93.33% because a linear boundary misses 18 faulty windows.
- **Best models:** the LSTM and the 1D-CNN are tied in three of the four cases. The 1D-CNN is ahead by one test
  window on clean TwoWheeler data.

## 5. Models used

All models take the 3 scaled features as input. Binary cases use one sigmoid output with BCE loss, and the
3-class cases use a softmax output with cross-entropy loss.

| Model | Architecture | Trainable params (2 / 3 classes) | Training |
|---|---|---|---|
| Logistic / Softmax Regression | Single linear layer, 3 → 1 (sigmoid) or 3 → 3 (softmax) | 4 / 12 | AdamW, lr 0.01 |
| SVM (RBF kernel) | Nystroem RBF approximation with 300 components, then a linear hinge-loss SVM trained by SGD (one-vs-rest for 3 classes) | – | 100 epochs, eta 0.005. gamma ∈ {0.1, 0.5, 1.0} and alpha ∈ {1e-4, 1e-3} chosen on validation accuracy. Selected values: gamma 0.1, alpha 1e-4 (OpenSource) and gamma 1.0, alpha 1e-4 (TwoWheeler) |
| **LSTM** | The feature vector is read as a sequence of 3 steps (Loudness → Sharpness → Roughness). Each scalar is embedded to 8 dimensions, then a 2-layer LSTM (hidden size 32, dropout 0.1 between layers), then the last hidden state goes to Dense 16 + ReLU + dropout 0.1, then the output | 14 385 / 14 419 | AdamW, lr 0.003 |
| 1D-CNN | Features treated as a 1-channel sequence of length 3. Conv1d(16, k=3) + BatchNorm + ReLU, then Conv1d(32, k=3) + BatchNorm + ReLU, then Dense 32 + dropout 0.2, then output | 4865 / 4931 | AdamW, lr 0.001 |

The settings shared by the PyTorch models are:

- weight decay 1e-4
- batch size 64
- ReduceLROnPlateau, which halves the learning rate after 10 epochs without improvement
- early stopping with patience 30, for at most 300 epochs, keeping the weights with the lowest validation loss
- seed 42

LSTM best epochs: 35 (OS clean), 55 (OS noisy), 182 (TW clean), 53 (TW noisy).

**Note on the LSTM input.** Each row of the dataset is one window with 3 feature values, so there is no time axis
inside a sample. The LSTM therefore reads the features as a short sequence, the same way the 1D-CNN treats them
as a 1-channel signal. This keeps the samples, splits and test sets identical for all four models, so the
comparison is fair. A time-series LSTM over consecutive windows would need a split by recording segment, not a
random split, to avoid leaking neighbouring windows into the test set.
