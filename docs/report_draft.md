# Vibration and Acoustic Health Monitoring of a PMSM-Driven Four-Wheeler Electric Vehicle Using Machine Learning

**Project Report: Phase 1 (First Draft)**

---

## Abstract

The traction motor is the part of an electric vehicle (EV) that most directly decides its performance, range and safety, so faults in it must be found early. This project develops a non-invasive health monitoring method for EV motors. The method uses sound and vibration signals, describes the sound with psychoacoustic (sound quality) features, and classifies the motor condition with machine learning (ML). A review of twelve recent studies (2022–2026) shows that sound quality metrics and ML can detect motor and bearing faults. It also shows that most of this work was done on industrial motors or test benches, and that few studies check how background noise affects the result. In Phase 1 the acoustic part of the method was tested on a brushless DC (BLDC) motor in two setups: a standalone motor (healthy, faulty, heavy load) and a motor fitted in a two-wheeler (healthy, faulty). Each setup was recorded with and without traffic noise. Loudness, sharpness and roughness were calculated for 1000 windows per class. Four models were trained on each of the four cases: logistic regression, SVM, LSTM and 1D-CNN. Without background noise, all models reached 100% test accuracy on the standalone motor and 99.0–99.67% on the two-wheeler. With traffic noise, the LSTM and the 1D-CNN were the most robust (96.67% and 99.67%). The faulty motor was never confused with another condition in the standalone setup. Noise mainly blurred the boundary between the healthy and the heavy-load conditions. These results support the use of psychoacoustic features for EV motor monitoring. Phase 2 will add vibration features, a tonality feature and the PMSM traction motor of a four-wheeler.

**Keywords:** electric vehicle, PMSM, BLDC, condition monitoring, psychoacoustics, sound quality metrics, vibration, machine learning, LSTM, 1D-CNN, SVM

---

## 1. Introduction

An electric vehicle uses one or more electric motors for propulsion and draws its energy from an onboard battery pack. Concerns about air pollution, fossil fuel use and climate change have made electric mobility mainstream. However, the benefits of EVs depend on the vehicles staying reliable and efficient over their whole service life. The component that most directly decides driving performance, efficiency and comfort is the traction motor. In modern passenger EVs this is usually a permanent magnet synchronous motor (PMSM) or a brushless DC (BLDC) motor.

The traction motor works under conditions that change all the time: acceleration, regenerative braking, changes in payload, slopes and different road surfaces. A motor fault can cause a breakdown, a safety hazard and costly downtime. Slow wear also lowers efficiency and so reduces driving range. **Motor health monitoring** means checking the condition of the machine from signals measured during operation. It makes condition-based maintenance possible: the motor is serviced when it needs it, not at fixed intervals.

Sound and vibration are attractive signals for EV motors because both can be measured without opening or modifying the motor. Vibration analysis is the most established method. Acoustic analysis is a contactless alternative. Psychoacoustic features describe how the human ear perceives a sound: loudness, sharpness, roughness, fluctuation strength and tonality. They capture changes that plain statistical features can miss. They also matter for EVs because, without engine noise, motor and driveline sounds are clearly heard inside the cabin. Sound quality is therefore a measure of both machine condition and ride comfort.

This report has five more parts. Section 2 reviews the literature. Section 3 states the research gap and the objectives. Section 4 describes the experimental setup and methodology. Section 5 presents the preliminary (Phase 1) work and its results. Sections 6 and 7 discuss the results, the limitations and the plan for Phase 2.

---

## 2. Literature Review

Twelve studies published between 2022 and 2026 were reviewed. They fall into four groups: (a) sound quality metrics for fault diagnosis, (b) reviews of condition monitoring and predictive maintenance, (c) acoustic and ML-based fault detection in motors and engines, and (d) ML for noise, vibration and harshness (NVH) in EVs.

### 2.1 Summary of the reviewed studies

**Table 1. Summary of the literature reviewed**

| S. No. | Title of research paper | Author(s) & year | Summary | Relevance to this project |
|---|---|---|---|---|
| 1 | An Efficient Diagnosis Approach for Bearing Faults Using Sound Quality Metrics | Mian et al. (2022) | Uses sound quality metrics to identify bearing faults, demonstrating the effectiveness of acoustic-based fault diagnosis. | Main basis for using psychoacoustic features (loudness, sharpness, roughness) as fault indicators. |
| 2 | A Comprehensive Review of Conventional and Intelligence-Based Approaches for the Fault Diagnosis and Condition Monitoring of Induction Motors | Kumar et al. (2022) | Reviews conventional and AI-based techniques for induction motor fault diagnosis and condition monitoring. | Background on monitoring signals (current, vibration, acoustic, thermal); shows the focus on industrial induction motors. |
| 3 | Motor and Bearing Multi-Fault Diagnosis with Sound Quality Metrics | Mishra et al. (2023) | Explores sound quality metrics for identifying multiple faults in motors and bearings. | Extends sound quality metrics from one fault to several faults; supports a multi-class setup (healthy / faulty / heavy load). |
| 4 | Interior Noise Optimization of Powertrain Induced Vibrations for an Electric Vehicle Using Machine Learning Methods | Fiedler et al. (2023) | Applies machine learning to optimize interior noise caused by powertrain-induced vibrations in electric vehicles. | Links powertrain vibration to perceived noise in EVs; supports recording sound and vibration together. |
| 5 | Optimization of Electric Vehicle Sound Package Based on LSTM with an Adaptive Learning Rate Forest and Multiple-Level Multiple-Object Method | Huang et al. (2023) | Uses LSTM-based machine learning to optimize the acoustic package of electric vehicles and improve sound performance. | Shows that LSTM models work on EV acoustic data; supports the choice of LSTM. |
| 6 | Simulating Noise, Vibration, and Harshness Advances in Electric Vehicle Powertrains: Strategies and Challenges | Horváth & Zelei (2024) | Discusses simulation techniques and challenges in improving NVH characteristics of electric vehicle powertrains. | Describes EV powertrain noise sources (electromagnetic, inverter switching, gear); supports adding tonality and order features. |
| 7 | Engine Fault Detection by Sound Analysis and Machine Learning | Akbalık et al. (2024) | Uses acoustic signal analysis and machine learning for detecting abnormal engine operating conditions. | Shows that sound + ML can detect abnormal operation in vehicles, not only on test rigs. |
| 8 | Multi-Objective Prediction of the Sound Insulation Performance of a Vehicle Body System Using Multiple Kernel Learning–Support Vector Regression | Sun et al. (2024) | Uses machine learning and support vector regression to predict vehicle body sound insulation performance. | Kernel (SVM-type) methods for vehicle acoustics; supports the RBF-kernel SVM used here. |
| 9 | Recent Advances in Vibration Analysis for Predictive Maintenance of Modern Automotive Powertrains | Shah et al. (2025) | Reviews vibration analysis techniques for fault detection and predictive maintenance of automotive powertrains. | Basis for the vibration features in Phase 2 (RMS, crest factor, kurtosis, FFT and order features). |
| 10 | AI-Powered Acoustic Analysis for Non-Intrusive Fault Detection in BLDC Motors of Electric Vehicles | Vanaraj et al. (2026) | Investigates AI-based acoustic analysis for non-intrusive fault detection in BLDC motors. | Closest to the Phase 1 work (acoustic fault detection on an EV BLDC motor); a direct point of comparison. |
| 11 | A Data-Driven Sound Analysis Approach for Detecting Mechanical and Electrical Anomalies in Motor Systems | Rizwana et al. (2026) | Applies data-driven sound analysis to identify mechanical and electrical abnormalities in motor systems. | Shows that sound carries both mechanical and electrical fault information. |
| 12 | Road Noise Prediction for Electric Vehicles Based on LSTM Network | Chen (2026) | Applies an LSTM neural network to predict road noise in electric vehicles, demonstrating the use of deep learning in automotive noise prediction. | Road noise is the background noise this project must work against; supports testing with traffic noise. |

### 2.2 Sound quality metrics for fault diagnosis

Mian et al. (2022) showed that sound quality metrics can separate healthy and faulty bearings. Mishra et al. (2023) extended this to several faults in motors and bearings. Both studies show that psychoacoustic features carry fault information that the overall sound pressure level does not. Both were done on test rigs, not on vehicle traction motors. This project uses the same family of features (loudness, sharpness, roughness, fluctuation strength and, in Phase 2, tonality) on a BLDC motor and then on an EV traction motor.

### 2.3 Condition monitoring and predictive maintenance

Kumar et al. (2022) reviewed conventional and AI-based methods for induction motors and found that intelligent methods are replacing manual threshold-based diagnosis. Shah et al. (2025) reviewed vibration analysis for modern automotive powertrains and named time-domain, frequency-domain and order-based features as the main tools for predictive maintenance. These reviews define the vibration features planned for Phase 2. They also show that most validated work is on industrial machines at constant speed and load.

### 2.4 Acoustic and ML-based fault detection

Akbalık et al. (2024) detected abnormal engine conditions from sound with ML. Vanaraj et al. (2026) applied AI-based acoustic analysis to BLDC motors in EVs, and Rizwana et al. (2026) detected both mechanical and electrical anomalies from motor sound. Together these studies show that sound alone can be enough for fault detection. Few of them report how background noise changes accuracy, and few compare classical and deep models on the same data split.

### 2.5 Machine learning for EV noise, vibration and harshness

Fiedler et al. (2023), Huang et al. (2023), Sun et al. (2024) and Chen (2026) used ML (including LSTM and kernel regression) to predict or optimise EV interior noise, sound packages, sound insulation and road noise. Horváth and Zelei (2024) described the NVH sources of EV powertrains: electromagnetic forces, inverter switching and gear mesh. These studies aim at comfort rather than fault detection. However, they show that LSTM and kernel models handle EV acoustic data well. They also describe the road and traffic noise that a monitoring system in a real vehicle must cope with.

---

## 3. Research Gap and Objectives

### 3.1 Research gap

From the review, four gaps were found:

1. Sound quality metrics for fault diagnosis were mostly tested on **test rigs and industrial machines** (Mian et al., 2022; Mishra et al., 2023; Kumar et al., 2022), not on EV traction motors.
2. Acoustic and vibration signals are **rarely combined** for EV motor monitoring. EV NVH studies (Fiedler et al., 2023; Horváth & Zelei, 2024) use them for comfort, not for motor health.
3. The **effect of background (road and traffic) noise** on fault-detection accuracy is seldom measured, although Chen (2026) shows that road noise is a major part of the EV acoustic field.
4. **Classical and deep models are seldom compared** on the same features, splits and test sets, so it is hard to tell which model is more robust.

### 3.2 Objectives

1. Acquire synchronised sound and vibration signals from an EV motor under different operating conditions (health state, load, speed) with and without background noise.
2. Extract psychoacoustic features (loudness, sharpness, roughness, fluctuation strength, tonality) and vibration features (time-domain, frequency-domain and order-based).
3. Train and compare ML models (SVM, LSTM, 1D-CNN, with logistic regression as a baseline) on acoustic, vibration and fused feature sets.
4. Measure the robustness of the models to background noise and changing operating conditions.
5. Deploy the best model on a Raspberry Pi for on-vehicle, IoT-enabled monitoring.

**Phase 1 (this report)** covers objectives 2–4 for the acoustic features on a BLDC motor.

---

## 4. Experimental Setup and Methodology

### 4.1 Planned setup (Phase 2: PMSM four-wheeler)

The main study uses a four-wheeler EV with a PMSM traction motor fed by an inverter. The motor drives the wheels through a reduction gear, so gear and bearing noise also reach the sensors. The inverter adds a tonal whine at its switching frequency.

**Table 2. Sensors**

| Signal | Sensor | Use |
|---|---|---|
| Sound | MEMS microphone | Records motor noise for psychoacoustic features |
| Vibration | Tri-axial MEMS accelerometer (ADXL series) | Measures housing acceleration in three axes |
| Sound (low-cost option) | Mobile phone microphone | Sound only; used in Phase 1 |

Signal path: **motor → MEMS sensors → microcontroller (Arduino) → Raspberry Pi (processing and ML model) → IoT dashboard**.

### 4.2 Methodology

1. Set the vehicle or motor in one operating condition.
2. Record sound and vibration together, with the motor speed.
3. Cut the recordings into short, equal windows (one window = one sample).
4. Calculate the acoustic and vibration features of each window.
5. Build a labelled dataset (about 1000 windows per class).
6. Split 70% / 15% / 15% into training, validation and test sets, stratified by class.
7. Train the ML models and evaluate them with accuracy, precision, recall, F1 and confusion matrices.
8. Repeat with background noise and compare.

The methodology flow chart (Fig. X) should be inserted here.

---

## 5. Preliminary Work (Phase 1): Acoustic Monitoring of a BLDC Motor

### 5.1 Data acquisition

A BLDC motor was recorded in two setups:

- **Setup A: standalone motor** (the "OpenSource" dataset): healthy, faulty and heavy load.
- **Setup B: two-wheeler**: motor fitted in a two-wheeler, healthy and faulty.

Each condition was recorded once without background noise and once with traffic noise, giving four cases.

**Table 3. Recording cases**

| Case | Setup | Background | Classes | Windows per class | Total windows |
|---|---|---|---|---|---|
| A1 | Standalone motor | Without noise | Healthy, Faulty, Heavy load | 1000 | 3000 |
| A2 | Standalone motor | With traffic noise | Healthy, Faulty, Heavy load | 1000 | 3000 |
| B1 | Two-wheeler | Without noise | Healthy, Faulty | 1000 | 2000 |
| B2 | Two-wheeler | With traffic noise | Healthy, Faulty | 1000 | 2000 |

The raw standalone-motor audio has 357 clips of 3.0 s each: 105 Good, 124 Broken and 128 Heavy load. A quality check found no clipping and no exact duplicate clips. The dominant frequency differed clearly between conditions (Good ≈ 618 Hz, Broken ≈ 953 Hz).

### 5.2 Feature extraction

Each recording was divided into 1000 windows in MATLAB. Psychoacoustic features were calculated with the Audio Toolbox functions `acousticLoudness`, `acousticSharpness` and `acousticRoughness`:

- **Loudness** (sone): how strong the sound seems.
- **Sharpness** (acum): how much high-frequency content the sound has.
- **Roughness** (asper): fast amplitude modulation, around 70 Hz.

Fluctuation strength was also calculated but was not used in the final models. Phone microphones are not calibrated, so the values are compared only within one setup.

**Table 4. Mean (standard deviation) of the features per class**

| Case | Class | Loudness | Sharpness | Roughness |
|---|---|---|---|---|
| A1 (without noise) | Healthy | 37.8 (0.8) | 1.64 (0.03) | 0.062 (0.015) |
| | Faulty | 38.7 (0.6) | 2.11 (0.02) | 0.107 (0.034) |
| | Heavy load | 45.4 (3.2) | 1.36 (0.05) | 0.049 (0.009) |
| A2 (with noise) | Healthy | 45.3 (2.9) | 1.41 (0.06) | 0.072 (0.018) |
| | Faulty | 52.3 (2.7) | 1.66 (0.07) | 0.097 (0.021) |
| | Heavy load | 49.3 (3.1) | 1.27 (0.04) | 0.063 (0.013) |
| B1 (without noise) | Healthy | 47.7 (1.7) | 2.27 (0.08) | 0.074 (0.021) |
| | Faulty | 30.6 (15.0) | 1.60 (0.26) | 0.103 (0.039) |
| B2 (with noise) | Healthy | 53.8 (2.4) | 2.16 (0.06) | 0.084 (0.027) |
| | Faulty | 36.3 (11.7) | 1.62 (0.25) | 0.101 (0.031) |

In both setups the faulty motor was **rougher** than the healthy one, as Mian et al. (2022) and Mishra et al. (2023) also found. In Setup A the faulty motor was also **sharper**. In Setup B the faulty motor was quieter on average, but its loudness varied much more.

### 5.3 Data preparation

- **Split:** 70 / 15 / 15 stratified train / validation / test (seed 42). Test sets: 450 windows (Setup A) and 300 windows (Setup B), 150 per class.
- **Log transform:** roughness was replaced by its base-10 logarithm because it is small and right-skewed.
- **Z-score standardisation:** fitted on the training set only, then applied to the validation and test sets, so no test information leaked into training.

**Table 5. Effect of normalisation on the LSTM (best validation loss / test accuracy)**

| Normalisation | A1 | A2 | B1 | B2 |
|---|---|---|---|---|
| None | 0.0000 / 100% | 0.118 / 94.7% | 0.025 / 99.7% | 0.084 / 97.7% |
| Standardisation only | 0.0000 / 100% | 0.074 / 96.2% | 0.0006 / 99.7% | 0.042 / 99.7% |
| Log + standardisation | 0.0000 / 100% | 0.073 / 96.7% | 0.0000 / 99.3% | 0.053 / 99.7% |

### 5.4 Models

**Table 6. Models used**

| Model | Architecture | Trainable parameters | Training |
|---|---|---|---|
| Logistic / Softmax regression (baseline) | One linear layer | 4 / 12 | AdamW, lr 0.01 |
| SVM (RBF kernel) | 300-component Nystroem RBF approximation + linear hinge-loss SVM (SGD); one-vs-rest for 3 classes | – | 100 epochs; gamma 0.1 (A) / 1.0 (B), alpha 1e-4, chosen on validation accuracy |
| LSTM | Features read as a 3-step sequence (Loudness → Sharpness → Roughness); 8-d embedding; 2 LSTM layers of 32 units; Dense 16 + ReLU; dropout 0.1 | ≈14 400 | AdamW, lr 0.003 |
| 1D-CNN | Conv1d(16, k=3) + BN + ReLU → Conv1d(32, k=3) + BN + ReLU → Dense 32; dropout 0.2 | ≈4 900 | AdamW, lr 0.001 |

Shared settings for the neural models: weight decay 1e-4, batch size 64, learning rate halved after 10 epochs without improvement, early stopping with patience 30 (at most 300 epochs), and the weights with the lowest validation loss kept. Two-class cases used a sigmoid output with binary cross-entropy. Three-class cases used softmax with cross-entropy. All seeds were fixed, so every run can be repeated exactly.

### 5.5 Results

**Table 7. Test accuracy**

| Model | A1: Standalone, no noise | A2: Standalone, noise | B1: Two-wheeler, no noise | B2: Two-wheeler, noise |
|---|---|---|---|---|
| Logistic regression | 100% | 95.33% | 99.33% | 93.33% |
| SVM (RBF) | 100% | 96.00% | 99.00% | 98.67% |
| LSTM | 100% | **96.67%** | 99.33% | **99.67%** |
| 1D-CNN | 100% | **96.67%** | **99.67%** | **99.67%** |

**Table 8. Macro-averaged precision, recall and F1 under background noise**

| Model | Case | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic regression | A2 | 95.37% | 95.33% | 95.33% |
| | B2 | 93.83% | 93.33% | 93.31% |
| SVM (RBF) | A2 | 96.19% | 96.00% | 95.99% |
| | B2 | 98.67% | 98.67% | 98.67% |
| LSTM | A2 | 96.73% | 96.67% | 96.66% |
| | B2 | 99.67% | 99.67% | 99.67% |
| 1D-CNN | A2 | 96.78% | 96.67% | 96.66% |
| | B2 | 99.67% | 99.67% | 99.67% |

**Table 9. Confusion matrices (rows = actual, columns = predicted)**
Setup A order: Healthy, Faulty, Heavy load. Setup B order: Healthy, Faulty.

| Model | A2 (noise) | B1 (no noise) | B2 (noise) |
|---|---|---|---|
| Logistic regression | [[137,0,13],[0,150,0],[8,0,142]] | [[149,1],[1,149]] | [[148,2],[18,132]] |
| SVM | [[135,0,15],[0,150,0],[3,0,147]] | [[150,0],[3,147]] | [[148,2],[2,148]] |
| LSTM | [[139,0,11],[0,150,0],[4,0,146]] | [[150,0],[2,148]] | [[150,0],[1,149]] |
| 1D-CNN | [[138,0,12],[0,150,0],[3,0,147]] | [[150,0],[1,149]] | [[150,0],[1,149]] |

All models classified every A1 test window correctly.

Figures to insert:
- Fig. 1: `charts/accuracy_comparison.png`: test accuracy with and without noise.
- Figs. 2–4: `charts/svm_confusion_matrices.png`, `charts/lstm_confusion_matrices.png`, `charts/cnn1d_confusion_matrices.png`.
- Fig. 5: `charts/lstm_loss_curves.png`: training and validation loss of the LSTM.

### 5.6 Key observations

1. **Without noise**, the standalone motor was classified perfectly by all models. On the two-wheeler, the 1–3 errors were all faulty windows predicted as healthy. These are the faulty windows whose loudness falls in the healthy range.
2. **With noise in Setup A**, accuracy fell by 3.3–4.7 points. **Every error was a Healthy ↔ Heavy-load mix-up. Faulty was never misclassified.** Traffic noise raised the loudness of all recordings, and the loudness gap between healthy and heavy load shrank from 7.6 to 4.0 sone.
3. **With noise in Setup B**, the LSTM and the 1D-CNN missed only one faulty window. The linear baseline dropped to 93.33% (18 faulty windows missed), so the noisy two-wheeler data needs a non-linear model.
4. **The LSTM and the 1D-CNN were the most robust models.** The 1D-CNN reached the same accuracy with about one-third of the parameters (≈4.9 k against ≈14.4 k). It also converged faster (best epoch 35–49, against 35–182 for the LSTM), which matters for deployment on a Raspberry Pi.

---

## 6. Discussion

**Comparison with the literature.** The Phase 1 results agree with Mian et al. (2022) and Mishra et al. (2023): psychoacoustic features separate healthy and faulty motors almost perfectly. They also extend those findings from test rigs to a motor fitted in a two-wheeler and recorded with a low-cost phone microphone. As in Vanaraj et al. (2026) and Rizwana et al. (2026), sound alone was enough to detect the fault. This study adds a measurement of how background noise affects each model. Noise mainly damaged the **load** information, not the **fault** information. This supports the remark of Chen (2026) and Horváth and Zelei (2024) that road and traffic noise must be considered in EV acoustics.

**Model choice.** The LSTM results agree with Huang et al. (2023) and Chen (2026), who used LSTMs successfully on EV acoustic data. The RBF-kernel SVM stayed competitive, as the kernel methods of Sun et al. (2024) suggest. It made the most errors of the three non-linear models in both two-wheeler cases. The 1D-CNN gave the best balance of accuracy, size and training time, so it is the first candidate for on-board deployment.

---

## 7. Limitations and Future Work (Phase 2)

**Limitations of Phase 1**

- **Few recordings per class.** Each class came from one recording per noise condition, and neighbouring windows are similar to each other. The data check also found many highly correlated clip pairs in the heavy-load class, and a simple RMS + spectral-centroid classifier reached 98.2%. The clean task is therefore easy, and the near-perfect clean accuracies should not be taken as proof that the method generalises.
- **Single hold-out split.** No repeated or k-fold cross-validation yet.
- **Separate models per noise condition.** Training and testing were always within one condition.
- **Sound only.** No vibration and no tonality feature yet.

**Planned work for Phase 2**

1. Move to the **PMSM traction motor of a four-wheeler EV**, with MEMS microphone and tri-axial MEMS accelerometer recorded together.
2. Add **tonality** (to follow inverter and gear whine) and **vibration features**: RMS, peak, crest factor, kurtosis, FFT band energies and speed-based order features (Shah et al., 2025).
3. Compare **acoustic-only, vibration-only and fused** datasets.
4. Record **more sessions, speeds and loads**, use split-by-recording and k-fold cross-validation, and test on noise conditions not seen in training.
5. **Deploy** the best model (likely the 1D-CNN) on a Raspberry Pi with an IoT dashboard.

---

## 8. Conclusion

Phase 1 showed that three psychoacoustic features (loudness, sharpness and roughness) recorded with a phone microphone can identify the health state of a BLDC motor with 99–100% accuracy in quiet conditions and 96.67–99.67% under traffic noise. Background noise mainly blurred the healthy/heavy-load boundary, while fault detection stayed reliable. The LSTM and the 1D-CNN were the most robust models, and the compact 1D-CNN is best suited for embedded use. These findings address the gaps found in the literature and justify the Phase 2 study: a fused acoustic–vibration monitoring system for a PMSM-driven four-wheeler EV.

---

## References

*(Complete the journal, volume and page details for each entry and match the required citation style.)*

1. Mian, T., Choudhary, A., & Fatima, S. (2022). An efficient diagnosis approach for bearing faults using sound quality metrics. *Applied Acoustics*, 195, 108839.
2. Kumar, R. R., Andriollo, M., Cirrincione, G., Cirrincione, M., & Tortella, A. (2022). A comprehensive review of conventional and intelligence-based approaches for the fault diagnosis and condition monitoring of induction motors. *Energies*, 15(23), 8938.
3. Mishra et al. (2023). Motor and bearing multi-fault diagnosis with sound quality metrics. [details to add]
4. Fiedler et al. (2023). Interior noise optimization of powertrain induced vibrations for an electric vehicle using machine learning methods. [details to add]
5. Huang et al. (2023). Optimization of electric vehicle sound package based on LSTM with an adaptive learning rate forest and multiple-level multiple-object method. [details to add]
6. Horváth & Zelei (2024). Simulating noise, vibration, and harshness advances in electric vehicle powertrains: Strategies and challenges. [details to add]
7. Akbalık et al. (2024). Engine fault detection by sound analysis and machine learning. [details to add]
8. Sun et al. (2024). Multi-objective prediction of the sound insulation performance of a vehicle body system using multiple kernel learning–support vector regression. [details to add]
9. Shah et al. (2025). Recent advances in vibration analysis for predictive maintenance of modern automotive powertrains. [details to add]
10. Vanaraj et al. (2026). AI-powered acoustic analysis for non-intrusive fault detection in BLDC motors of electric vehicles. [details to add]
11. Rizwana et al. (2026). A data-driven sound analysis approach for detecting mechanical and electrical anomalies in motor systems. [details to add]
12. Chen (2026). Road noise prediction for electric vehicles based on LSTM network. [details to add]