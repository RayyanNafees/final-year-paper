# Effect of Background Noise on Model Accuracy

![Test accuracy: noisy vs. without-noise recordings](../charts/accuracy_comparison.png)

Each model was trained and tested separately on every dataset case (70 / 15 / 15 split). The
accuracies below come from each case's held-out test set: 450 samples for OpenSource
(Healthy / Faulty / Heavy Load) and 300 samples for Two-Wheeler (Healthy / Faulty). The inputs are
Loudness, Sharpness and Roughness.

## OpenSource dataset (3 classes: Healthy, Faulty, Heavy Load)

### SVM (RBF kernel)
- **Without noise: 100%.** The clean recordings separate perfectly, mainly on Sharpness and Loudness.
- **With noise: 96.00%,** a drop of 4.0 points. All 18 errors are Healthy ↔ Heavy Load mix-ups (15 Healthy
  predicted as Heavy Load, 3 the other way round). Faulty is still detected perfectly.
- Its errors lean towards flagging healthy motors as heavily loaded.

### LSTM
- **Without noise: 100%,** with zero misclassifications.
- **With noise: 96.67%,** a drop of 3.33 points and joint-best with the 1D-CNN. The 15 errors are 11 Healthy → Heavy
  Load and 4 Heavy Load → Healthy.
- The LSTM reads the three features one after another (Loudness → Sharpness → Roughness), so its gates can weigh
  each feature against the ones before it. This helps where noise raises the loudness floor and the Healthy and
  Heavy Load clusters overlap.

### 1D-CNN
- **Without noise: 100%.**
- **With noise: 96.67%,** tied with the LSTM. Its 15 errors are 12 Healthy → Heavy Load and 3 Heavy Load → Healthy.
- Its convolution filters learn combinations of neighbouring features (Loudness + Sharpness, Sharpness +
  Roughness), which helps separate the overlapping noisy classes.

### Logistic / Softmax Regression (linear baseline)
- **Without noise: 100%. With noise: 95.33%** (21 Healthy ↔ Heavy Load errors), the weakest of the four models.

## Two-Wheeler dataset (2 classes: Healthy, Faulty)

### SVM (RBF kernel)
- **Without noise: 99.00%** (3 faulty windows predicted as healthy).
- **With noise: 98.67%,** a small drop of 0.33 points (4 of 300 samples: 2 Faulty missed, 2 Healthy flagged).

### LSTM
- **Without noise: 99.33%** (2 faulty windows missed). **With noise: 99.67%** (1 faulty window missed).
- Noise has **no harmful effect** here. Healthy and faulty two-wheeler sounds differ strongly in Loudness and
  Sharpness, and the LSTM still separates them after noise is added.

### 1D-CNN
- **Without noise: 99.67%. With noise: 99.67%.** Noise has **no effect** on accuracy.
- It reaches its best weights early (35 epochs noisy, 49 clean). The LSTM needs 53 and 182 epochs.

### Logistic / Softmax Regression (linear baseline)
- **Without noise: 99.33%. With noise: 93.33%.** A linear boundary misses 18 noisy faulty windows. This is the
  largest drop of any model on this dataset, and it shows that the noisy two-wheeler data needs a non-linear model.

## Overall comparison
- **Noise hurts the 3-class OpenSource task more** (−3.3 to −4.7 points across all models) than the 2-class
  Two-Wheeler task, where the non-linear models move by only −0.3 to +0.3 points. Noise mainly blurs the *Healthy vs. Heavy Load* boundary. *Faulty* is
  never confused with *Heavy Load* in either dataset.
- **Most robust models: LSTM and 1D-CNN.** Both reach the highest noisy-data accuracy on both datasets (96.67% and
  99.67%). The 1D-CNN is one test window ahead on clean Two-Wheeler data, and it is about three times smaller
  (≈4.9 k against ≈14.4 k parameters).
- **Without background noise,** all models reach 100% on OpenSource and 99.0–99.67% on Two-Wheeler.
