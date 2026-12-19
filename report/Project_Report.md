---
title: "Acoustic Health Monitoring of Electric Vehicle Motors Using Psychoacoustic Features and Machine Learning"
subtitle: "Project Report"
date: "December 2026"
---

# Abstract {.unnumbered}

The traction motor decides how an electric vehicle (EV) drives, how far it goes on a charge and how safe it is. A fault in the motor should therefore be found early, before it stops the vehicle. In this project we study whether the sound of a motor is enough to tell its condition. We describe the sound with three psychoacoustic features: loudness, sharpness and roughness. They follow how the human ear hears a sound.

We used two data sources. The first is a brushless DC (BLDC) motor fitted in a two-wheeler and recorded in our lab in a healthy and a faulty state. The second is an open-source dataset of a standalone BLDC motor in three states: healthy, faulty and heavy load. Each source has one version without background noise and one with traffic noise, which gives four test cases. We cut every recording into 1000 windows per class and calculated the features of each window.

We trained three models on each case: a support vector machine (SVM) with an RBF kernel, a one-dimensional convolutional neural network (1D-CNN) and a long short-term memory network (LSTM). Without background noise, all three models classified every test window of the standalone motor correctly. On the two-wheeler they reached 99.0 to 99.67%. With traffic noise, the LSTM and the 1D-CNN were the most robust, with 96.67% on the standalone motor and 99.67% on the two-wheeler. Noise only mixed up the healthy and heavy-load states. No model ever confused the faulty motor with the heavy-load motor. The next stage adds vibration, fuses it with sound, and moves to the PMSM traction motor of a four-wheeler.

**Keywords:** electric vehicle, BLDC motor, condition monitoring, psychoacoustics, sound quality metrics, machine learning, SVM, 1D-CNN, LSTM

\newpage

# Introduction

## Electric vehicles and why they matter

An electric vehicle is a road vehicle that is driven by one or more electric motors. It takes its energy from an onboard store, which is nearly always a battery pack, and not from burning fuel [1]. EVs are usually grouped by how they store and supply that energy. Battery electric vehicles run on the battery alone. Hybrid and plug-in hybrid vehicles combine a battery with a combustion engine. Fuel cell vehicles make their electricity on board from hydrogen [1].

For a long time EVs were a niche product. Three things changed that. Cities started to suffer from poor air, oil prices became hard to predict, and the link between transport emissions and climate change became clear. At the same time batteries became cheaper and lighter, and power electronics and motor drives improved a lot [1], [2]. Today electric mobility is a mainstream choice in most large car markets.

The case for EVs rests on sustainable development. The idea is to meet the mobility needs of today without damaging the environment and economy that later generations will depend on. Fossil fuels are limited, their prices swing, and burning them releases greenhouse gases and pollutes city air [3]. An EV has no tailpipe, so it gives no local emissions. It turns stored energy into motion far more efficiently than a combustion engine. It can also be charged from renewable sources such as solar and wind [1], [2].

These benefits only hold if the vehicle stays reliable for its whole service life. A vehicle that breaks down early, or that loses efficiency as it ages, gives back part of what it saved. This puts a lot of weight on the condition of the main powertrain parts, and above all on the traction motor [2].

## Main parts of an electric vehicle

An EV is made of several subsystems that work together. The energy storage system is usually a lithium-ion battery pack. A battery management system watches its voltage, current and temperature and keeps every cell in a safe range [2]. A power electronic converter, normally an inverter, turns the battery's direct current into the alternating current that the motor needs. It controls the voltage and current that reach the motor, based on commands from the vehicle control unit. That control unit reads the driver's pedal and brake inputs and coordinates the whole powertrain [1].

The traction motor turns electrical energy into torque. In most passenger EVs the torque goes to the wheels through a single fixed-ratio reduction gear, a differential and the drive shafts. Unlike a petrol car, there is no multi-speed gearbox, because an electric motor gives useful torque over a very wide speed range. The vehicle also has a charging system, a thermal management system and a regenerative braking system. Auxiliary loads such as air conditioning and lights complete it [1], [4].

Of all these parts, the motor has the most direct effect on how the vehicle feels to drive. It decides acceleration, top speed, efficiency and, because there is no engine noise to hide it, a large part of what the passengers hear.

## Traction motors used in electric vehicles

A traction motor has a hard job. It must give high torque at low speed to start the vehicle and climb hills. It must give high power over a wide speed range for cruising. It should be efficient, compact and light, and it should handle short overloads. It also has to work as a generator during regenerative braking, when it slows the vehicle and sends energy back to the battery [4].

Several motor types have been used to meet these needs:

- **Brushed DC motors** were common in early EVs because they are simple to control. Their brushes and commutator wear out and need maintenance, so they have mostly been replaced [4].
- **Induction motors** are strong, fairly cheap and handle harsh conditions well. They do not need magnets. They are still used in many commercial vehicles and in some passenger cars [4].
- **Permanent magnet synchronous motors (PMSM) and brushless DC (BLDC) motors** give the highest power density and efficiency. They dominate modern passenger EVs, two-wheelers and e-bikes. Their weak point is that they need rare-earth magnets, which are costly and come from a small number of suppliers [3], [4].
- **Switched reluctance and synchronous reluctance motors** have no magnets at all. They are simple and tolerate high temperatures, but they tend to have torque ripple and are often noisy [3], [4].

A BLDC motor and a PMSM are built in a very similar way. Both have permanent magnets on the rotor and windings on the stator. The main difference is the shape of the back-EMF and of the current. A BLDC motor uses trapezoidal currents and simple six-step switching, which makes it cheap and common in two-wheelers. A PMSM uses sinusoidal currents and field-oriented control, which gives smoother torque and is the usual choice in four-wheelers. Because the two are so close, a method that works on a BLDC motor is a reasonable first step towards a PMSM.

## Faults in electric vehicle motors

A traction motor works under conditions that change all the time. It speeds up, slows down, brakes regeneratively and carries different loads on different roads. Over time this causes wear, and sometimes it causes faults. The common faults in permanent magnet motors fall into a few groups [5], [7]:

- **Bearing faults.** Bearings carry the rotor and see every bump in the road. Wear, poor lubrication and contamination cause pits and cracks in the races and balls. Bearing faults are the most frequent mechanical fault in electric machines.
- **Stator winding faults.** Heat and voltage stress slowly break down the insulation of the windings. This can lead to a short circuit between turns, which grows quickly if nobody notices it.
- **Rotor and magnet faults.** High temperature or strong reverse fields can partly demagnetise the rotor magnets. This lowers torque and adds unwanted harmonics to the motor's forces.
- **Eccentricity and misalignment.** If the rotor is not centred in the stator, the air gap becomes uneven. This produces unbalanced magnetic pull, extra vibration and extra noise.
- **Load-related problems.** Overloading, a damaged gear or a stiff drive train make the motor work harder than it should. This is not always a fault in the motor itself, but it changes how the motor sounds and vibrates and it speeds up wear.

Each of these faults changes the forces inside the motor. Those forces make the housing vibrate, and the vibrating housing radiates sound. This is the physical link that the whole project relies on: if the condition of the motor changes, its vibration and its sound change too.

## Motor health monitoring

Motor health monitoring means checking the condition of a machine from signals measured while it runs. Typical signals are stator current, temperature, vibration and acoustic emission. The aim is to notice any departure from normal behaviour at an early stage [5], [6].

There are three broad ways to maintain a machine:

1. **Reactive maintenance:** run the machine until it fails, then repair it. This is cheap at first but leads to sudden breakdowns.
2. **Preventive maintenance:** service the machine at fixed intervals, whether it needs it or not. This avoids many failures but wastes time and parts.
3. **Predictive or condition-based maintenance:** service the machine when its measured condition says it is needed. This keeps the benefits of the first two and avoids their costs [5], [7].

For an EV, condition-based maintenance is especially useful. The traction motor is safety-critical. A sudden loss of drive can strand the vehicle, put its passengers and other road users at risk, and lead to costly downtime. A motor that slowly degrades also loses efficiency, which shortens the driving range and works against the reason for going electric in the first place. Reliable monitoring lets the owner plan repairs, lowers running costs and extends the life of the motor [5], [7].

Monitoring methods based on current, vibration, temperature and sound have been studied for many years. Most of that work, however, was done on industrial motors running at a fixed speed in a factory or on a test bench [5], [7]. Vehicle motors are a harder case, because their speed and load never stay still.

## Sound and vibration as monitoring signals

Of all the possible signals, vibration and sound suit EV motors best. Both can be measured without opening the motor or cutting into its wiring. Both carry rich information about the electromagnetic and mechanical state of the machine.

Vibration analysis is the most established method. An accelerometer on the motor housing picks up the forces from the bearings, the rotor and the magnetic field. Time-domain values such as the RMS level, the crest factor and the kurtosis show how strong and how spiky the vibration is. A frequency spectrum shows at which frequencies the energy sits, and this often points to a specific fault [12].

Acoustic analysis is a contactless alternative. A microphone near the motor picks up the sound that the vibrating housing radiates. It needs no mounting on the motor itself, and a simple microphone is very cheap. A phone, for example, already carries a good one. The challenge with sound is that it also picks up everything else nearby, such as traffic, wind and other machines [13].

## Psychoacoustic features

The simplest way to describe a sound is its sound pressure level in decibels. This one number hides a lot. Two sounds with the same level can feel very different, one smooth and one harsh. Psychoacoustics is the study of how people actually perceive sound. It gives a set of sound quality metrics that describe a sound the way the ear hears it [25]. We use the following:

- **Loudness** (unit: sone) describes how strong a sound seems. It takes into account that the ear is more sensitive to some frequencies than others. A sound of 2 sone seems twice as loud as a sound of 1 sone.
- **Sharpness** (unit: acum) describes how much high-frequency content a sound has. A high sharpness sounds shrill or metallic. A worn bearing or a rubbing part often raises sharpness.
- **Roughness** (unit: asper) describes fast changes in the strength of a sound, at modulation rates of roughly 15 to 300 Hz, with a peak near 70 Hz. These fast changes make a sound feel harsh or grating. Many faults cause exactly this kind of modulation, because they repeat once per revolution or once per pole pass.
- **Fluctuation strength** (unit: vacil) describes slow changes in the strength of a sound, around 4 Hz.
- **Tonality** describes how strongly a sound is made of clear tones rather than broadband noise. In a PMSM, the inverter adds a clear whine at its switching frequency, so tonality is a natural feature for the later stage of this work.

Sound quality metrics have already been used to separate healthy and faulty bearings and gears [8], [9], [15]. They react to short, changing events that plain statistical features can miss. They also matter for EVs in a second way. Without engine noise, the sounds of the motor and drive line are clearly heard inside the cabin. Sound quality is therefore a measure of both the condition of the machine and the comfort of the ride [16], [18].

## Machine learning for condition monitoring

Real driving makes the signals of an EV motor non-stationary. Speed and torque change with acceleration, braking, passengers and payload, slopes and road surface. Smooth asphalt, rough roads and potholes all excite the powertrain, and the effect shows up in both the vibration and the sound [10]. A fixed threshold that works at one speed in the lab may fail on the road.

Machine learning (ML) handles this better. An ML model learns the patterns that separate one condition from another directly from labelled examples. It can combine many features at once and can find boundaries that a person would not set by hand. For these reasons ML has become a main tool in data-driven condition monitoring of rotating machines [11].

ML models used for fault diagnosis fall into two families:

- **Classical models** work on features that a person has chosen, such as our psychoacoustic metrics. The support vector machine (SVM) is a well-known example. It finds the boundary between classes that leaves the widest possible margin, and with a kernel it can draw curved boundaries [27]. SVMs work well on small and medium datasets and are widely used for machine condition classification [13].
- **Deep learning models** are neural networks with several layers. A one-dimensional convolutional neural network (1D-CNN) slides small filters along a signal or feature sequence and learns local patterns by itself [14]. A long short-term memory network (LSTM) reads a sequence one step at a time and keeps a memory of what it has seen [26]. LSTMs have been used for EV sound packages and for road noise prediction [17], [24].

In this project we compare one model from the classical family (SVM) with two deep models (1D-CNN and LSTM), on the same features and the same data splits.

## Problem statement

From the literature (Chapter 2) we found four gaps:

1. Sound quality metrics for fault diagnosis were mostly tested on test rigs and industrial machines, not on the motors of electric vehicles [8], [15].
2. Sound and vibration are rarely used together to monitor the health of an EV motor. EV studies that use both signals mostly aim at comfort, not at faults [16], [18].
3. Few studies measure how much background noise from roads and traffic lowers the accuracy of an acoustic monitoring system, even though road noise is a large part of the sound field of an EV [24].
4. Classical and deep models are seldom compared on the same features, splits and test sets, so it is hard to say which one is more robust.

## Objectives

The overall aim is a machine learning-based health monitoring method for EV motors that uses sound and vibration under changing operating conditions. The specific objectives are:

1. Record motor sound, and later vibration, under different health states and loads, with and without background noise.
2. Calculate psychoacoustic features for every short window of the recording.
3. Train and compare an SVM, a 1D-CNN and an LSTM on these features.
4. Measure how robust each model is when background noise is present.
5. Extend the method to vibration, fuse it with sound, and test it on the PMSM of a four-wheeler.

This report covers objectives 1 to 4 for sound on a BLDC motor. Objective 5 is the future work.

## Organisation of the report

Chapter 2 reviews twelve studies from 2022 to 2026. Chapter 3 describes the two experimental setups, the feature extraction and the data preparation. Chapter 4 explains the three models and presents the results. Chapter 5 describes the future work with vibration and fusion. Chapter 6 gives the conclusions.

\newpage

# Literature Review

We reviewed twelve studies published in the last five years (2022 to 2026). They fall into four groups:

- sound quality metrics for fault diagnosis,
- reviews of condition monitoring and predictive maintenance,
- acoustic and ML-based fault detection in motors and engines,
- ML for noise, vibration and harshness (NVH) in EVs.

Table 1 lists them in order of year.

Table: Table 1. Summary of the literature reviewed (2022 to 2026)

| S. No. | Year | Author(s) | Summary | Remark |
|:--:|:--:|:------|:--------------------------|:------------------|
| 1 | 2022 | Mian et al. [8] | *An efficient diagnosis approach for bearing faults using sound quality metrics.* Uses sound quality metrics to identify bearing faults and shows that acoustic diagnosis works. | Main basis for using loudness, sharpness and roughness as fault indicators. Done on a test rig. |
| 2 | 2022 | Kumar et al. [6] | *A comprehensive review of conventional and intelligence-based approaches for the fault diagnosis and condition monitoring of induction motors.* Reviews classical and AI-based methods for induction motors. | Gives the background on current, vibration, acoustic and thermal monitoring. Focus is on industrial motors. |
| 3 | 2023 | Mishra et al. [15] | *Motor and bearing multi-fault diagnosis with sound quality metrics.* Uses sound quality metrics to identify several faults in motors and bearings. | Supports a multi-class setup like our healthy / faulty / heavy-load case. |
| 4 | 2023 | Fiedler et al. [16] | *Interior noise optimization of powertrain induced vibrations for an electric vehicle using machine learning methods.* Uses ML to reduce interior noise caused by powertrain vibration in an EV. | Links powertrain vibration to the noise heard in the cabin. Supports recording sound and vibration together. |
| 5 | 2023 | Huang et al. [17] | *Optimization of electric vehicle sound package based on LSTM with an adaptive learning rate forest and multiple-level multiple-object method.* Uses an LSTM-based model to optimise the acoustic package of an EV. | Shows that LSTMs work on EV acoustic data. Supports our choice of the LSTM. |
| 6 | 2024 | Horváth & Zelei [18] | *Simulating noise, vibration, and harshness advances in electric vehicle powertrains: strategies and challenges.* Reviews simulation of EV powertrain NVH and its open problems. | Names the noise sources of an EV powertrain (magnetic forces, inverter switching, gears). Supports adding tonality. |
| 7 | 2024 | Akbalık et al. [19] | *Engine fault detection by sound analysis and machine learning.* Uses sound and ML to detect abnormal engine conditions. | Shows that sound plus ML can detect faults on real vehicles, not only on test rigs. |
| 8 | 2024 | Sun et al. [20] | *Multi-objective prediction of the sound insulation performance of a vehicle body system using multiple kernel learning–support vector regression.* Uses kernel-based SVR to predict sound insulation of a vehicle body. | Kernel (SVM-type) methods handle vehicle acoustic data well. Supports our RBF-kernel SVM. |
| 9 | 2025 | Shah et al. [21] | *Recent advances in vibration analysis for predictive maintenance of modern automotive powertrains.* Reviews vibration analysis for fault detection and predictive maintenance of powertrains. | Basis for the vibration features in the future work (RMS, crest factor, kurtosis, spectra, orders). |
| 10 | 2026 | Vanaraj et al. [22] | *AI-powered acoustic analysis for non-intrusive fault detection in BLDC motors of electric vehicles.* Studies AI-based acoustic analysis for fault detection in EV BLDC motors. | Closest to our work. A direct point of comparison. |
| 11 | 2026 | Rizwana et al. [23] | *A data-driven sound analysis approach for detecting mechanical and electrical anomalies in motor systems.* Uses data-driven sound analysis to find mechanical and electrical faults in motors. | Shows that sound carries both mechanical and electrical fault information. |
| 12 | 2026 | Chen [24] | *Road noise prediction for electric vehicles based on LSTM network.* Uses an LSTM to predict road noise in EVs. | Road noise is the background noise our method must work against. Supports testing with traffic noise. |

## Sound quality metrics for fault diagnosis

Mian et al. [8] showed that sound quality metrics separate healthy and faulty bearings. Mishra et al. [15] went further and identified several faults in motors and bearings with the same kind of features. Both studies show that psychoacoustic features carry fault information that the overall sound level does not. Both were done on test rigs, not on vehicle motors. We use the same family of features on a BLDC motor, first in a two-wheeler and later in a four-wheeler.

## Condition monitoring and predictive maintenance

Kumar et al. [6] reviewed classical and AI-based methods for induction motors. They found that intelligent methods are taking over from manual, threshold-based diagnosis. Shah et al. [21] reviewed vibration analysis for modern automotive powertrains. They name time-domain, frequency-domain and order-based features as the main tools for predictive maintenance. These two reviews shape the vibration part of our future work. They also confirm that most proven work so far is on industrial machines at constant speed and load.

## Acoustic and ML-based fault detection

Akbalık et al. [19] detected abnormal engine conditions from sound with machine learning. Vanaraj et al. [22] applied AI-based acoustic analysis to BLDC motors in EVs, and Rizwana et al. [23] found both mechanical and electrical faults from motor sound. Together they show that sound alone can be enough to detect a fault. Few of them report how background noise changes accuracy. Few compare classical and deep models on the same data split.

## Machine learning for EV noise, vibration and harshness

Fiedler et al. [16], Huang et al. [17], Sun et al. [20] and Chen [24] used ML, including LSTMs and kernel regression, to predict or reduce EV interior noise, sound packages, sound insulation and road noise. Horváth and Zelei [18] described the NVH sources of EV powertrains: magnetic forces, inverter switching and gear mesh. These studies aim at comfort rather than at faults. Still, they show that LSTMs and kernel models handle EV acoustic data well, and they describe the road and traffic noise that a monitoring system in a real vehicle has to cope with.

## Summary of the review

The review points to one clear opening. Psychoacoustic features and ML can detect motor faults on test rigs. EV studies use similar tools for comfort. Very little work brings the two together for EV motor health, and very little checks what background noise does to the result. Our work sits in that gap.

\newpage

# Experimentation

The work uses two data sources: a two-wheeler recorded in our lab and an open-source dataset of a standalone BLDC motor. Both go through the same feature extraction and data preparation. Figure 1 shows the full flow.

![Figure 1. Methodology used in this work.](figures/methodology_flow.png){width=52%}

## Setup 1: two-wheeler in the lab

The first setup is a BLDC hub motor fitted in a two-wheeler. We recorded it in our lab in two health states:

- **Healthy:** the motor in normal working order.
- **Faulty:** the same type of motor with a fault.

The sound was recorded with a mobile phone microphone. A phone is the low-cost sound option of our planned sensor set (Table 2). We kept the phone at the same position for every recording so that the recordings can be compared. Each state was recorded twice: once in quiet conditions, and once with traffic noise in the background.

Table: Table 2. Sensors of the full monitoring system

| Signal | Sensor | Use |
|:----|:--------|:------------|
| Sound | MEMS microphone | Records the motor noise for the psychoacoustic features |
| Vibration | Tri-axial MEMS accelerometer (ADXL series) | Measures the acceleration of the motor housing in three axes (future work) |
| Sound (low-cost option) | Mobile phone microphone | Records sound only. Used in this stage of the work |

In the full system the MEMS sensors are read by a microcontroller (Arduino). The data then goes to a Raspberry Pi, which stores the recordings, calculates the features and runs the trained model. An IoT layer on top will show the motor condition on a phone or a dashboard. The signal path is:

**motor → MEMS sensors → microcontroller → Raspberry Pi (features and ML model) → IoT dashboard**

## Setup 2: open-source standalone motor

The second setup uses an open-source dataset of a standalone BLDC motor, run on its own outside any vehicle. It has three states:

- **Healthy** ("Good"),
- **Faulty** ("Broken"),
- **Heavy load.**

The raw audio has 357 clips of 3.0 s each at 44.1 kHz: 105 healthy, 124 faulty and 128 heavy-load clips. We checked the clips before use. None of them clip, and no two clips are exact copies. The main frequency differs clearly between states: about 618 Hz for the healthy motor and about 953 Hz for the faulty one. As with the two-wheeler, the dataset has one version without background noise and one with traffic noise.

## The four test cases

Together the two setups give four cases (Table 3). Each case is a separate dataset. We train and test each model on each case on its own.

Table: Table 3. The four test cases

| Case | Setup | Background | Classes | Windows per class | Total windows |
|:--:|:------|:------|:----------|:--:|:--:|
| A1 | Open-source standalone motor | Without noise | Healthy, Faulty, Heavy load | 1000 | 3000 |
| A2 | Open-source standalone motor | With traffic noise | Healthy, Faulty, Heavy load | 1000 | 3000 |
| B1 | Lab two-wheeler | Without noise | Healthy, Faulty | 1000 | 2000 |
| B2 | Lab two-wheeler | With traffic noise | Healthy, Faulty | 1000 | 2000 |

## Feature extraction

We imported the recordings into MATLAB and cut each one into 1000 windows. For every window we calculated three psychoacoustic features with the Audio Toolbox functions `acousticLoudness`, `acousticSharpness` and `acousticRoughness`:

- **Loudness** in sone,
- **Sharpness** in acum,
- **Roughness** in asper.

Each window became one row of a CSV file, and the class label came from the name of the recording. Phone microphones are not calibrated sound level meters, so we treat the values as relative. We compare them only within one setup, never across setups.

Table 4 shows the mean and standard deviation of each feature per class.

Table: Table 4. Mean (standard deviation) of the features per class

| Case | Class | Loudness (sone) | Sharpness (acum) | Roughness (asper) |
|:--|:--|:--:|:--:|:--:|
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

A few patterns stand out:

- In both setups the faulty motor is **rougher** than the healthy one. Mian et al. [8] and Mishra et al. [15] found the same.
- On the standalone motor the faulty state is also clearly **sharper** (2.11 against 1.64 acum).
- The heavy-load state is the loudest and the least sharp when there is no noise.
- On the two-wheeler the faulty motor is quieter on average, but its loudness varies a lot more (standard deviation 11.7 to 15.0 sone, against 1.7 to 2.4 for the healthy motor).
- Traffic noise raises the loudness of every class. On the standalone motor it shrinks the loudness gap between healthy and heavy load from 7.6 to 4.0 sone. This is about the same as the spread inside each class, so we expect these two classes to overlap under noise.

## Data preparation

Every class contributes exactly 1000 windows, so all four datasets are balanced and need no resampling. We split each dataset, stratified by class, into 70% for training, 15% for validation and 15% for testing, with a fixed random seed of 42. The test sets hold 450 windows for setup A and 300 windows for setup B, with 150 windows per class. We used the test set only once, for the final evaluation. All choices about scaling, stopping and model settings were made on the training and validation sets.

The three features have very different scales. Loudness lies between about 17 and 76 sone, sharpness between about 1.1 and 2.7 acum, and roughness between about 0.008 and 0.37 asper. Roughness is also skewed to the right. We applied two steps:

1. **Log transform.** Roughness is always positive, so we replaced it by its base-10 logarithm. This spreads out the small values and stops a few large ones from dominating.
2. **Z-score scaling.** We shifted every feature to zero mean and scaled it to unit variance:
$$z_j = \frac{x_j - \mu_j}{\sigma_j}$$
We computed the mean $\mu_j$ and standard deviation $\sigma_j$ from the training set only, then applied them unchanged to the validation and test sets. In this way no information from the test data leaks into training.

To check that these steps help, we trained the LSTM on the same splits with three versions of the data (Table 5). Without any scaling, the noisy cases gave the lowest accuracy and the highest validation loss. Scaling raised the noisy accuracies from 94.7% to 96.2% and from 97.7% to 99.7%. Adding the log transform gave the lowest validation loss in three of the four cases. It also gave the best accuracy in case A2, so we kept it.

Table: Table 5. Effect of normalisation on the LSTM (best validation loss / test accuracy)

| Normalisation | A1 | A2 | B1 | B2 |
|:--------|:--:|:--:|:--:|:--:|
| None (raw features) | 0.0000 / 100% | 0.118 / 94.7% | 0.025 / 99.7% | 0.084 / 97.7% |
| Scaling only | 0.0000 / 100% | 0.074 / 96.2% | 0.0006 / 99.7% | 0.042 / 99.7% |
| Log + scaling (used) | 0.0000 / 100% | 0.073 / 96.7% | 0.0000 / 99.3% | 0.053 / 99.7% |

\newpage

# Work Done

In this chapter we describe the three models, how we trained them, and the results on the four cases. All models take the same input: a vector $z = [z_1, z_2, z_3]$ of the three scaled features of one window. We built the SVM with scikit-learn [31] and the neural networks with PyTorch [32].

## Support vector machine (SVM)

An SVM separates two classes with the boundary that leaves the widest margin between them [27]. To draw curved boundaries we use the radial basis function (RBF) kernel, which measures how close two windows are:
$$k(z, z') = \exp\left(-\gamma \lVert z - z' \rVert^2\right)$$

A full kernel matrix over thousands of windows is slow to work with, so we approximate it with the Nyström method [28]. We pick $m = 300$ training windows as landmarks and map every window to
$$\phi(z) = K_{mm}^{-1/2}\, k_m(z)$$
where $K_{mm}$ is the kernel between the landmarks and $k_m(z)$ is the kernel between $z$ and each landmark. A linear SVM then works on $\phi(z)$:
$$f(z) = w^\top \phi(z) + b$$

With labels $y \in \{-1, +1\}$, we find the weights by minimising the hinge loss with an L2 penalty:
$$J(w, b) = \frac{1}{N} \sum_{i=1}^{N} \max\big(0,\; 1 - y_i f(z_i)\big) + \frac{\alpha}{2} \lVert w \rVert^2$$

We minimise $J$ with stochastic gradient descent for 100 epochs, which also lets us record the loss after each epoch. For the three-class cases we train one SVM per class (one-vs-rest) and pick the class with the highest score. We chose $\gamma$ from $\{0.1, 0.5, 1.0\}$ and $\alpha$ from $\{10^{-4}, 10^{-3}\}$ by validation accuracy. The chosen values were $\gamma = 0.1$ for the standalone motor, $\gamma = 1.0$ for the two-wheeler, and $\alpha = 10^{-4}$ for both.

## One-dimensional convolutional neural network (1D-CNN)

The 1D-CNN treats the three features of a window as a short one-channel signal $z[1], z[2], z[3]$ [14]. A convolution filter $c$ of size 3, with zero padding at the ends, slides along this signal:
$$y_c[t] = b_c + \sum_{k=-1}^{1} w_c[k]\; z[t+k]$$

Each output therefore mixes one feature with its neighbours, for example loudness with sharpness. After each convolution we apply batch normalisation [29] and the ReLU activation:
$$\hat{y} = \gamma_c \frac{y - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}} + \beta_c, \qquad \mathrm{ReLU}(u) = \max(0, u)$$
where $\mu_B$ and $\sigma_B^2$ are the mean and variance over the mini-batch.

The network has two convolution layers with 16 and 32 filters. Their output has $32 \times 3 = 96$ values. We flatten it and pass it to a dense layer of 32 neurons with ReLU and a dropout of 0.2, and then to the output layer. The model has about 4 900 trainable parameters.

## Long short-term memory network (LSTM)

One window has no time axis of its own. We therefore let the LSTM read the three features one after the other, as a short sequence $z_1, z_2, z_3$ (loudness, then sharpness, then roughness). Each value is first lifted into 8 dimensions by a shared linear layer:
$$e_t = W_e\, z_t + b_e, \qquad e_t \in \mathbb{R}^8$$

At each step an LSTM cell [26] updates its memory $c_t$ and its hidden state $h_t$ through three gates:
$$
\begin{aligned}
i_t &= \sigma(W_i e_t + U_i h_{t-1} + b_i) &&\text{input gate}\\
f_t &= \sigma(W_f e_t + U_f h_{t-1} + b_f) &&\text{forget gate}\\
o_t &= \sigma(W_o e_t + U_o h_{t-1} + b_o) &&\text{output gate}\\
\tilde{c}_t &= \tanh(W_c e_t + U_c h_{t-1} + b_c) &&\text{candidate memory}\\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t\\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
$$

Here $\sigma$ is the sigmoid function and $\odot$ is element-wise multiplication. The forget gate decides how much of the earlier features to keep. By the last step the cell has weighed roughness against loudness and sharpness. We stack two LSTM layers of 32 hidden units, with a dropout of 0.1 between them. The last hidden state of the top layer goes to a small head:
$$a = \mathrm{ReLU}(W_1 h_3 + b_1) \in \mathbb{R}^{16}, \qquad s = W_2 a + b_2$$
The LSTM has about 14 400 trainable parameters.

Reading the features as a sequence keeps the samples, splits and test sets the same for all three models. This makes the comparison fair.

## Output layer, loss and training

For the two-wheeler (two classes) the 1D-CNN and the LSTM give one score $s$. The probability of the faulty class is the sigmoid of the score, and the loss is binary cross-entropy:
$$p = \frac{1}{1 + e^{-s}}, \qquad \mathcal{L} = -\big[\,y \log p + (1 - y)\log(1 - p)\,\big]$$

For the standalone motor (three classes) they give one score per class. We use softmax with cross-entropy:
$$p_k = \frac{e^{s_k}}{\sum_{j} e^{s_j}}, \qquad \mathcal{L} = -\log p_{y}$$

We trained both networks with the AdamW optimiser [30] and the settings in Table 6. The learning rate is halved when the validation loss does not improve for 10 epochs. Training stops when the validation loss does not improve for 30 epochs, and we keep the weights from the epoch with the lowest validation loss. All random seeds are fixed, so every run gives exactly the same result.

Table: Table 6. Model and training settings

| Setting | SVM | 1D-CNN | LSTM |
|:------|:------|:------|:------|
| Input | 3 scaled features | 3 features as a 1-channel signal | 3 features as a 3-step sequence |
| Structure | Nyström RBF (300) + linear SVM | Conv(16) + Conv(32) + Dense(32) | Embed(8) + 2 × LSTM(32) + Dense(16) |
| Trainable parameters | – | $\approx$ 4 900 | $\approx$ 14 400 |
| Loss | Hinge | Cross-entropy | Cross-entropy |
| Optimiser | SGD, step 0.005 | AdamW, lr 0.001 | AdamW, lr 0.003 |
| Epochs | 100 | $\le$ 300, early stopping | $\le$ 300, early stopping |
| Batch size / weight decay | – | 64 / $10^{-4}$ | 64 / $10^{-4}$ |

Figure 2 shows the training and validation loss of the LSTM. In every case the two curves stay close together, so the model did not overfit. The LSTM reached its best validation loss after 35 to 55 epochs in three cases and after 182 epochs in the clean two-wheeler case. The 1D-CNN was faster, with best epochs between 35 and 49 (Figure 3).

![Figure 2. Training and validation loss of the LSTM in the four cases. The dashed line marks the epoch whose weights were kept.](../charts/lstm_loss_curves.png){width=80%}

![Figure 3. Training and validation loss of the 1D-CNN in the four cases.](../charts/cnn1d_loss_curves.png){width=80%}

## Performance measures

We judge each model on its test set. Accuracy is the share of test windows that the model classifies correctly:
$$\text{Accuracy} = \frac{\text{correct predictions}}{\text{total test windows}}$$

We also report the macro-averaged precision, recall and F1-score, which give each class equal weight. The confusion matrix $C$ shows where the errors are: $C_{ij}$ counts the windows of true class $i$ that the model predicted as class $j$. The diagonal holds the correct predictions. Anything off the diagonal shows which conditions get mixed up.

## Results

Table 7 gives the test accuracy of the three models in the four cases, and Figure 4 compares them with and without noise.

Table: Table 7. Test accuracy of the three models

| Model | A1: Standalone, without noise | A2: Standalone, with noise | B1: Two-wheeler, without noise | B2: Two-wheeler, with noise |
|:----|:--:|:--:|:--:|:--:|
| SVM (RBF) | 100% | 96.00% | 99.00% | 98.67% |
| 1D-CNN | 100% | **96.67%** | **99.67%** | **99.67%** |
| LSTM | 100% | **96.67%** | 99.33% | **99.67%** |

![Figure 4. Test accuracy with and without background noise for the standalone motor (left) and the two-wheeler (right). The axis starts at 90%.](../charts/accuracy_comparison.png){width=100%}

The classes are balanced, so precision, recall and F1 stay very close to the accuracy (Table 8).

Table: Table 8. Macro-averaged precision, recall and F1 on the test sets

| Model | Case | Precision | Recall | F1 |
|:----|:--:|:--:|:--:|:--:|
| SVM (RBF) | A2 | 96.19% | 96.00% | 95.99% |
| | B1 | 99.02% | 99.00% | 99.00% |
| | B2 | 98.67% | 98.67% | 98.67% |
| 1D-CNN | A2 | 96.78% | 96.67% | 96.66% |
| | B1 | 99.67% | 99.67% | 99.67% |
| | B2 | 99.67% | 99.67% | 99.67% |
| LSTM | A2 | 96.73% | 96.67% | 96.66% |
| | B1 | 99.34% | 99.33% | 99.33% |
| | B2 | 99.67% | 99.67% | 99.67% |

All three models score 100% on precision, recall and F1 in case A1, so it is left out of Table 8.

Figures 5 to 7 show the confusion matrices of the three models. In each figure the top row is the standalone motor and the bottom row is the two-wheeler. The left column is with noise and the right column is without noise.

![Figure 5. Confusion matrices of the SVM for the four cases.](../charts/svm_confusion_matrices.png){width=74%}

![Figure 6. Confusion matrices of the 1D-CNN for the four cases.](../charts/cnn1d_confusion_matrices.png){width=74%}

![Figure 7. Confusion matrices of the LSTM for the four cases.](../charts/lstm_confusion_matrices.png){width=74%}

## Discussion of the results

**Without background noise (cases A1 and B1).** All three models classified every test window of the standalone motor correctly. On the two-wheeler they made between one and three errors out of 300: the SVM made 3, the LSTM 2 and the 1D-CNN 1. Every one of these errors was a faulty window that the model called healthy. Table 4 explains why. The loudness of the faulty two-wheeler motor varies a lot, and a few of its windows fall inside the healthy range.

**With background noise on the standalone motor (case A2).** Accuracy fell to between 96.00% and 96.67%. Every error was a mix-up between the healthy and the heavy-load states:

- SVM: 18 errors out of 300 healthy and heavy-load windows (15 healthy called heavy load, 3 the other way round).
- 1D-CNN: 15 errors (12 healthy called heavy load, 3 the other way round).
- LSTM: 15 errors (11 healthy called heavy load, 4 the other way round).

No model ever confused the faulty motor with another state. The traffic noise raised the loudness of all recordings and brought the healthy and heavy-load classes close together, as Table 4 showed. The fault itself, which shows mainly in sharpness and roughness, stayed easy to see.

**With background noise on the two-wheeler (case B2).** The LSTM and the 1D-CNN each missed only one faulty window and reached 99.67%. The SVM made four errors: two faulty windows called healthy and two healthy windows called faulty.

**Which model is best?** The LSTM and the 1D-CNN were the most robust models. They reached the same, highest accuracy in both noisy cases. The 1D-CNN was one test window better on the clean two-wheeler data. It also has about a third of the LSTM's parameters and reaches its best weights sooner. This makes it the easier model to run on a Raspberry Pi. The LSTM is a close second, and its gates give a clear way to weigh one feature against another. The SVM was close behind both. It made the most errors of the three in both two-wheeler cases and in the noisy standalone case.

**Comparison with the literature.** Our results agree with Mian et al. [8] and Mishra et al. [15]: psychoacoustic features separate healthy and faulty motors almost perfectly. We extend that finding from test rigs to a motor fitted in a two-wheeler and recorded with a phone. Like Vanaraj et al. [22] and Rizwana et al. [23], we found that sound alone is enough to detect the fault. In addition, we measured how background noise affects each model. Noise mainly harmed the **load** information, not the **fault** information. This supports the point made by Chen [24] and by Horváth and Zelei [18] that road and traffic noise must be part of any EV acoustic study. The good results of the LSTM agree with Huang et al. [17] and Chen [24], who used LSTMs on EV acoustic data.

**Limits of this stage.** Each class came from one recording per noise condition, and neighbouring windows of the same recording are similar. A data check of the standalone audio found many highly correlated clips in the heavy-load class. A very simple classifier on two basic sound features already reached 98.2%. The clean task is therefore easy, and the clean accuracies close to 100% do not yet prove that the method works on new motors. We also validated each model on one held-out split only, and trained each model within one noise condition. The future work in Chapter 5 deals with these points.

\newpage

# Future Work

The results so far use sound only, on BLDC motors. The next stage keeps the same method but adds a second signal, moves to a bigger motor and makes the tests closer to real driving. The main idea is **vibration + sound**.

## Four-wheeler with a PMSM traction motor

We will move from the BLDC motor to the PMSM traction motor of a four-wheeler EV. The PMSM is fed by an inverter and runs with field-oriented control. It drives the wheels through a reduction gear, so gear and bearing noise will also reach the sensors. The inverter adds a tonal whine at its switching frequency. Before the tests we will note the nameplate data: rated power, rated speed, and the number of poles and slots. We need these to locate the motor's harmonics in the spectrum. We will record the motor speed together with the signals, since the harmonics of a PMSM move with speed.

## Vibration features

A tri-axial MEMS accelerometer (ADXL series) will be fixed firmly on the motor housing close to the bearing end. A second one can go on the motor mounting bracket to show how much vibration passes into the body. From each window of the vibration signal we will calculate [12], [21]:

- **Time-domain features:** RMS value (overall energy), peak value, crest factor and kurtosis (how spiky the signal is). Spiky vibration often comes from a damaged bearing.
- **Frequency-domain features:** the dominant frequency and the energy in selected frequency bands, from an FFT of each window.
- **Order-based features:** the energy at multiples of the rotation frequency and of the electrical frequency. A change at these orders can point to imbalance, an electrical fault or a magnet problem.

We will calculate these features for each of the three axes and for the resultant acceleration. On the sound side we will add **tonality**, which can follow the inverter and gear whine, and bring back **fluctuation strength**.

## Fusion of vibration and sound

Sound and vibration will be read through the same acquisition chain, so they share one time base. Both signals will be cut into windows in exactly the same way. Each sample will then have a sound part and a vibration part from the same moment of motor operation. We will build three versions of the dataset:

1. **Sound only:** the psychoacoustic features.
2. **Vibration only:** the time, frequency and order features.
3. **Fused:** both sets joined into one feature vector for each window. This is a simple form of sensor fusion at the feature level.

We will train the SVM, the 1D-CNN and the LSTM on all three versions. Comparing them will show directly whether vibration adds useful information to sound. We expect vibration to help most where sound alone struggled: telling healthy and heavy-load states apart under traffic noise. Noise in the air reaches the microphone but hardly reaches an accelerometer fixed on the housing. If the simple fused vector works well, we will also try fusion inside the network, where separate branches learn from sound and from vibration and are joined before the output layer.

## More realistic tests

To show that the method works beyond our recordings, we plan to:

- record more sessions, speeds, loads and road surfaces,
- split the data by recording, so that windows from one recording never appear in both training and testing,
- use k-fold cross-validation to report how much the accuracy varies,
- train on mixed noise conditions and test on noise conditions that the model has not seen.

## Deployment

After training, we will place the best model on the Raspberry Pi. Live data from the MEMS sensors will pass through the microcontroller. The Raspberry Pi will calculate the same features, and the model will report the condition of the motor. The result will go through the IoT layer to a phone or a dashboard for remote monitoring. The 1D-CNN is the first candidate, because it is small and fast and gave the best accuracy in this stage.

\newpage

# Conclusion

This project set out to answer two questions. Is the sound of an electric vehicle motor, described by psychoacoustic features, enough to tell its health state? And how well does this hold up under background noise?

We worked with two BLDC motor setups. The first was a two-wheeler that we recorded in our lab in a healthy and a faulty state. The second was an open-source dataset of a standalone motor in healthy, faulty and heavy-load states. Each setup had one version without background noise and one with traffic noise. We cut every recording into 1000 windows per class and described each window by three features: loudness, sharpness and roughness. We then trained three models on each of the four cases: an SVM with an RBF kernel, a 1D-CNN and an LSTM.

The main findings are:

1. **Psychoacoustic features carry clear fault information.** In both setups the faulty motor was rougher than the healthy one. On the standalone motor it was also sharper. With these three features alone, all models identified the health state of the standalone motor perfectly in quiet conditions. On the two-wheeler they reached 99.0 to 99.67%.
2. **Background noise mainly affects the load information, not the fault information.** With traffic noise, accuracy on the standalone motor dropped to 96.00 to 96.67%. Every error was a mix-up between the healthy and heavy-load states. No model ever confused the faulty motor with another state. On the two-wheeler, noise had almost no effect on the neural networks.
3. **The LSTM and the 1D-CNN were the most robust models.** Both reached 96.67% on the noisy standalone motor and 99.67% on the noisy two-wheeler. The SVM came close behind, with 96.00% and 98.67%.
4. **The 1D-CNN is the best fit for on-board use.** It matched or beat the LSTM in every case with about a third of the parameters, and it trained faster.

These results support the use of low-cost acoustic monitoring for EV motors. A phone microphone and three psychoacoustic features were enough to find a faulty motor, even with traffic noise in the background.

The results also have limits. Each class came from a small number of recordings, and the clean task turned out to be easy. Each model was also tested on one held-out split only, and within one noise condition. The near-perfect clean results should therefore be read as a first proof that the idea works, not as final proof that it works on any motor.

The next stage addresses these limits. It moves to the PMSM traction motor of a four-wheeler and adds vibration features from a MEMS accelerometer. It then fuses vibration with sound and tests the models on more recordings and unseen conditions. The final aim is a compact model on a Raspberry Pi that reports the health of the motor live through an IoT dashboard.

\newpage

# References {.unnumbered}

::: {.refs}
[1] C. C. Chan, "The state of the art of electric, hybrid, and fuel cell vehicles," *Proceedings of the IEEE*, vol. 95, no. 4, pp. 704–718, 2007.

[2] M. A. Hannan, M. M. Hoque, A. Mohamed, and A. Ayob, "Review of energy storage systems for electric vehicle applications: Issues and challenges," *Renewable and Sustainable Energy Reviews*, vol. 69, pp. 771–789, 2017.

[3] J.-R. Riba, C. López-Torres, L. Romeral, and A. Garcia, "Rare-earth-free propulsion motors for electric vehicles: A technology review," *Renewable and Sustainable Energy Reviews*, vol. 57, pp. 367–379, 2016.

[4] Z. Q. Zhu and D. Howe, "Electrical machines and drives for electric, hybrid, and fuel cell vehicles," *Proceedings of the IEEE*, vol. 95, no. 4, pp. 746–765, 2007.

[5] S. Nandi, H. A. Toliyat, and X. Li, "Condition monitoring and fault diagnosis of electrical motors—A review," *IEEE Transactions on Energy Conversion*, vol. 20, no. 4, pp. 719–729, 2005.

[6] R. R. Kumar, M. Andriollo, G. Cirrincione, M. Cirrincione, and A. Tortella, "A comprehensive review of conventional and intelligence-based approaches for the fault diagnosis and condition monitoring of induction motors," *Energies*, vol. 15, no. 23, p. 8938, 2022.

[7] Y. Merizalde, L. Hernández-Callejo, and O. Duque-Perez, "State of the art and trends in the monitoring, detection and diagnosis of failures in electric induction motors," *Energies*, vol. 10, no. 7, p. 1056, 2017.

[8] T. Mian, A. Choudhary, and S. Fatima, "An efficient diagnosis approach for bearing faults using sound quality metrics," *Applied Acoustics*, vol. 195, p. 108839, 2022.

[9] P. V. Kane and A. B. Andhare, "Critical evaluation and comparison of psychoacoustics, acoustics and vibration features for gear fault correlation and classification," *Measurement*, vol. 154, p. 107495, 2020.

[10] L. Dostal, H. Grossert, D. A. Duecker, M. Grube, D. C. Kreuter, K. Sandmann, B. Zillmann, and R. Seifried, "Predictability of vibration loads from experimental data by means of reduced vehicle models and machine learning," *IEEE Access*, vol. 8, pp. 177180–177194, 2020.

[11] Y. Lei, B. Yang, X. Jiang, F. Jia, N. Li, and A. K. Nandi, "Applications of machine learning to machine fault diagnosis: A review and roadmap," *Mechanical Systems and Signal Processing*, vol. 138, p. 106587, 2020.

[12] R. B. Randall and J. Antoni, "Rolling element bearing diagnostics—A tutorial," *Mechanical Systems and Signal Processing*, vol. 25, no. 2, pp. 485–520, 2011.

[13] G. Jombo and Y. Zhang, "Acoustic-based machine condition monitoring—Methods and challenges," *Eng*, vol. 4, no. 1, pp. 47–79, 2023.

[14] S. Kiranyaz, O. Avci, O. Abdeljaber, T. Ince, M. Gabbouj, and D. J. Inman, "1D convolutional neural networks and applications: A survey," *Mechanical Systems and Signal Processing*, vol. 151, p. 107398, 2021.

[15] Mishra et al., "Motor and bearing multi-fault diagnosis with sound quality metrics," 2023.

[16] U. Fiedler et al., "Interior noise optimization of powertrain induced vibrations for an electric vehicle using machine learning methods," in *Automotive Acoustics Conference 2023*, Springer Vieweg, pp. 88–104, 2025, doi: 10.1007/978-3-658-46555-1_7.

[17] H. Huang et al., "Optimization of electric vehicle sound package based on LSTM with an adaptive learning rate forest and multiple-level multiple-object method," *Mechanical Systems and Signal Processing*, vol. 187, p. 109932, 2023.

[18] K. Horváth and A. Zelei, "Simulating noise, vibration, and harshness advances in electric vehicle powertrains: Strategies and challenges," *World Electric Vehicle Journal*, vol. 15, no. 8, p. 367, 2024.

[19] F. Akbalık, A. Yıldız, Ö. F. Ertuğrul, and H. Zan, "Engine fault detection by sound analysis and machine learning," *Applied Sciences*, vol. 14, no. 15, p. 6532, 2024.

[20] Sun et al., "Multi-objective prediction of the sound insulation performance of a vehicle body system using multiple kernel learning–support vector regression," 2024.

[21] R. Shah, V. Mittal, and M. Lotwin, "Recent advances in vibration analysis for predictive maintenance of modern automotive powertrains," *Vibration*, vol. 8, no. 4, p. 68, 2025.

[22] Vanaraj et al., "AI-powered acoustic analysis for non-intrusive fault detection in BLDC motors of electric vehicles," 2026.

[23] T. Rizwana, K. Srinivas et al., "A data-driven sound analysis approach for detecting mechanical and electrical anomalies in motor systems," *International Journal of AI Electronics and Nexus Energy*, vol. 2, no. 2, p. 138, 2026, doi: 10.64751/6zm2mk04.

[24] Chen, "Road noise prediction for electric vehicles based on LSTM network," 2026.

[25] H. Fastl and E. Zwicker, *Psychoacoustics: Facts and Models*, 3rd ed. Berlin: Springer, 2007.

[26] S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.

[27] C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, no. 3, pp. 273–297, 1995.

[28] C. K. I. Williams and M. Seeger, "Using the Nyström method to speed up kernel machines," in *Advances in Neural Information Processing Systems 13*, pp. 682–688, 2001.

[29] S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in *Proceedings of the 32nd International Conference on Machine Learning*, pp. 448–456, 2015.

[30] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *International Conference on Learning Representations (ICLR)*, 2019.

[31] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[32] A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in *Advances in Neural Information Processing Systems 32*, pp. 8024–8035, 2019.
:::
