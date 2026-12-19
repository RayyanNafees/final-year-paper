# Project report: how it was made and how to edit it

This file explains everything you need to rebuild or edit the project report. It lists the instructions it was built from, where every number and figure comes from, and the exact build commands.

## 1. The final document

| File | What it is |
|---|---|
| `report/Project_Report.md` | **The source.** Edit this file, then rebuild. |
| `report/Project_Report.pdf` | Built from the source with pandoc + tectonic (LaTeX). |
| `report/Project_Report.docx` | Built from the source with pandoc, using the Word styles in `report/reference.docx`. |
| `report/figures/methodology_flow.png` | Methodology flowchart (Figure 1). Made by `report/make_figures.py`. |
| `report/make_figures.py` | Draws the flowchart and prints the per-class feature table (Table 4). |
| `report/make_reference_docx.py` | Builds `report/reference.docx`: Times New Roman 12 pt, 1.5 line spacing, black bold headings. |
| `report/pagebreak.lua` | Pandoc filter. Turns `\newpage` lines into page breaks in the Word file too. |

Title: *Acoustic Health Monitoring of Electric Vehicle Motors Using Psychoacoustic Features and Machine Learning*, "Project Report", December 2026. The title page has no names, roll numbers or supervisor yet.

## 2. The instructions the report was built from

### 2.1 The request

The report had to be made from **our own results**, follow the layout in two handwritten notebook pages, follow a voice note, use the 12 papers listed below for the literature review, and be "humanised" with the ASD-STE100 skill so it does not read like AI text. Output: PDF and DOCX, committed and pushed to this repo, and sent first to Telegram for corrections.

### 2.2 The handwritten layout (two notebook pages)

Transcribed from the photos:

- Top corner note: "ANN, SVM, 1D-CNN → LSTM". The ANN is replaced by the LSTM, so the models are **SVM, 1D-CNN and LSTM**.
- **Abstract**
- **1. Introduction**: 7–8 pages, leading into the literature.
- **2. Literature**: papers of the last 5 years (2021–2026). Table columns: **Year | Author | Summary | Remark**. 12 papers.
- **3. Experimentation**: 4–5 pages. (1) Lab two-wheeler (2W). (2) Open-source dataset.
- **4. Work done**: 8–10 pages.
- **5. Future work**: 2–3 pages. Points: FW (four-wheeler), vibration, fusion. Boxed note: "Vib + Sound".
- **6. Conclusion**: 2 pages.
- **References**: about 30.

### 2.3 The voice note (transcript as given)

> yeah you have to do one thing already my old report i am sending you that file can you give that prompt on the cloud my cloud is not heavy data support me i have to send photos in the group that is 7 to 8 pages okay and apart from that, I will review a tabular form of literature which I already sent you to the official group and the experimental set up will be the same after this you have to add the LSTM models and just add the graph DNA and attack okay and end with future scope do we are trying to do this work taking vibrations also okay and please sir send me first send me I will put the corrections

How it was read:

- Introduction of 7–8 pages.
- The literature review is a table of the papers already shared.
- The experimental setup stays the same as in the old report and the paper.
- Add the LSTM model and its graphs (results, accuracy, confusion matrices).
- End with future scope: the same work with vibration added.
- Send the draft first for corrections.

The audio file itself (`drash-audio-instruction.ogg`) is outside the repo and was not transcribed by us. Only the text above was used.

### 2.4 The literature list (as given)

| S. No. | Title | Author(s) & year | Summary |
|---|---|---|---|
| 1 | An Efficient Diagnosis Approach for Bearing Faults Using Sound Quality Metrics | Mian et al. (2022) | Uses sound quality metrics to identify bearing faults, demonstrating the effectiveness of acoustic-based fault diagnosis. |
| 2 | A Comprehensive Review of Conventional and Intelligence-Based Approaches for the Fault Diagnosis and Condition Monitoring of Induction Motors | Kumar et al. (2022) | Reviews conventional and AI-based techniques for induction motor fault diagnosis and condition monitoring. |
| 3 | Motor and Bearing Multi-Fault Diagnosis with Sound Quality Metrics | Mishra et al. (2023) | Explores sound quality metrics for identifying multiple faults in motors and bearings. |
| 4 | Interior Noise Optimization of Powertrain Induced Vibrations for an Electric Vehicle Using Machine Learning Methods | Fiedler et al. (2023) | Applies machine learning to optimize interior noise caused by powertrain-induced vibrations in electric vehicles. |
| 5 | Optimization of Electric Vehicle Sound Package Based on LSTM with an Adaptive Learning Rate Forest and Multiple-Level Multiple-Object Method | Huang et al. (2023) | Uses LSTM-based machine learning to optimize the acoustic package of electric vehicles and improve sound performance. |
| 6 | Simulating Noise, Vibration, and Harshness Advances in Electric Vehicle Powertrains: Strategies and Challenges | Horváth & Zelei (2024) | Discusses simulation techniques and challenges in improving NVH characteristics of electric vehicle powertrains. |
| 7 | Engine Fault Detection by Sound Analysis and Machine Learning | Akbalık et al. (2024) | Uses acoustic signal analysis and machine learning for detecting abnormal engine operating conditions. |
| 8 | Multi-Objective Prediction of the Sound Insulation Performance of a Vehicle Body System Using Multiple Kernel Learning–Support Vector Regression | Sun et al. (2024) | Uses machine learning and support vector regression to predict vehicle body sound insulation performance. |
| 9 | Recent Advances in Vibration Analysis for Predictive Maintenance of Modern Automotive Powertrains | Shah et al. (2025) | Reviews vibration analysis techniques for fault detection and predictive maintenance of automotive powertrains. |
| 10 | AI-Powered Acoustic Analysis for Non-Intrusive Fault Detection in BLDC Motors of Electric Vehicles | Vanaraj et al. (2026) | Investigates AI-based acoustic analysis for non-intrusive fault detection in BLDC motors. |
| 11 | A Data-Driven Sound Analysis Approach for Detecting Mechanical and Electrical Anomalies in Motor Systems | Rizwana et al. (2026) | Applies data-driven sound analysis to identify mechanical and electrical abnormalities in motor systems. |
| 12 | Road Noise Prediction for Electric Vehicles Based on LSTM Network | Chen (2026) | Applies an LSTM neural network to predict road noise in electric vehicles. |

## 3. Decisions made while writing

- **Models:** SVM (RBF kernel), 1D-CNN and LSTM only. Logistic regression is trained by `train.py` as a baseline but is left out of the report, because the layout lists three models. The ANN is not used anywhere.
- **Features:** loudness, sharpness and roughness. Fluctuation strength is not in the CSVs in `data/`, so it is not used. It returns in the future work, together with tonality.
- **Experimental setup:** taken from the paper (`paper/Full_Paper_PMSM_EV_Health_Monitoring.docx`) and the old draft (`docs/report_draft.md`), as the voice note asked. The Introduction expands the paper's introduction.
- **Style:** ASD-STE100 skill in "STE-flavored" mode: short sentences (about 25 words or less), active voice, "we", no semicolons, no marketing words, one idea per sentence. The word "robust" is kept on purpose, because it is the technical term for holding up under noise. Checker command:
  `uv run python -I <skill-dir>/scripts/ste-lint.py --disable synonym-rotation,passive-voice,present-perfect report/Project_Report.md`
  Tables, equations (LaTeX `\;` looks like a semicolon to it) and references give expected false alarms.

## 4. Where the content comes from

### 4.1 Data

| Source | Location | Used for |
|---|---|---|
| Lab two-wheeler, healthy / faulty, with and without traffic noise | `data/TwoWheeler/...` (CSV, 1000 windows per class) | Cases B1 and B2 |
| Open-source standalone BLDC motor, healthy / faulty / heavy load, with and without noise | `data/OpenSource/...` (CSV, 1000 windows per class) | Cases A1 and A2 |
| Raw open-source audio (357 WAV clips, 3.0 s, 44.1 kHz) | Not in the repo. Local folder `project-phase-1/data/{Good,Broken,Heavy load}` | The clip counts, the 618 Hz / 953 Hz dominant frequencies and the 98.2% simple-baseline figure, all from the local `dataset_report.md` of that folder |

The CSV features were calculated in MATLAB (Audio Toolbox: `acousticLoudness`, `acousticSharpness`, `acousticRoughness`) before this repo existed.

### 4.2 Numbers, tables and figures

| In the report | Comes from | How to regenerate |
|---|---|---|
| Table 4 (feature mean and std per class) | `data/` | `uv run report/make_figures.py` prints it |
| Table 5 (normalisation test on the LSTM) | A one-off run: `train.train_lstm` on raw features, on scaled features (`make_split(..., log_features=[])`) and on the normal split | Not scripted in the repo. The values are also in `docs/preliminary.md` |
| Tables 7 and 8, all error counts, best epochs | `charts/metrics.json` | `uv run train.py --out-dir charts` |
| Figure 1 (flowchart) | `report/figures/methodology_flow.png` | `uv run report/make_figures.py` |
| Figures 2 and 3 (loss curves) | `charts/lstm_loss_curves.png`, `charts/cnn1d_loss_curves.png` | `uv run train.py --out-dir charts` |
| Figure 4 (accuracy bars) | `charts/accuracy_comparison.png` | `uv run plot_accuracy.py` |
| Figures 5 to 7 (confusion matrices) | `charts/{svm,cnn1d,lstm}_confusion_matrices.png` | `uv run train.py --out-dir charts` |
| Model equations (Chapter 4) | Written from `train.py` (same architecture and settings) | – |

All seeds are fixed (seed 42), so a rerun gives the same numbers.

### 4.3 References

- **[1]–[14]:** taken from the reference list of `paper/Full_Paper_PMSM_EV_Health_Monitoring.docx`.
- **[15]–[24]:** the papers of the literature list. Publication details were looked up by web search in December 2026:
  - complete: Fiedler [16] (Automotive Acoustics Conference 2023, Springer, pp. 88–104), Huang [17] (MSSP 187, 109932), Horváth & Zelei [18] (WEVJ 15(8), 367), Akbalık [19] (Applied Sciences 14(15), 6532), Shah [21] (Vibration 8(4), 68), Rizwana [23] (IJ AI Electronics and Nexus Energy 2(2), 138).
  - **still incomplete:** Mishra [15], Sun [20], Vanaraj [22], Chen [24]. Add journal, volume and pages.
  - Mian [8] and Kumar [6] already had full details in the paper.
- **[25]–[32]:** standard method references added for the techniques used: Fastl & Zwicker (psychoacoustics), Hochreiter & Schmidhuber (LSTM), Cortes & Vapnik (SVM), Williams & Seeger (Nyström), Ioffe & Szegedy (batch norm), Loshchilov & Hutter (AdamW), scikit-learn, PyTorch.

## 5. Structure and page counts

| Section | Target | Actual (PDF) |
|---|---|---|
| Title, contents, abstract | – | 4 |
| 1. Introduction | 7–8 | 8 |
| 2. Literature Review | – | 4 |
| 3. Experimentation | 4–5 | 5 |
| 4. Work Done | 8–10 | 11 |
| 5. Future Work | 2–3 | 3 |
| 6. Conclusion | 2 | 2 |
| References | ~30 | 32 entries, 4 pages |

Total: 41 pages.

## 6. How to rebuild

Tools: pandoc, tectonic (both installed through scoop), uv.

From the repo root:

```powershell
# figures and Word style template (only when they change)
uv run report/make_figures.py
uv run --with python-docx python report/make_reference_docx.py
```

From the `report/` folder:

```powershell
# PDF: go through a .tex file so LaTeX reads the images straight from the repo
pandoc Project_Report.md --from=markdown --number-sections --toc --lua-filter=pagebreak.lua -s -o Project_Report.tex --top-level-division=chapter -V documentclass=report -V fontsize=12pt -V linestretch=1.4 -V geometry:margin=2.5cm -V colorlinks=true -V linkcolor=black -V urlcolor=blue -V header-includes='\usepackage{float}\floatplacement{figure}{H}\usepackage{caption}\captionsetup{labelformat=empty,font=small}\usepackage{etoolbox}\AtBeginEnvironment{longtable}{\small\setstretch{1.05}}'
tectonic Project_Report.tex
Remove-Item Project_Report.tex

# DOCX
pandoc Project_Report.md --from=markdown --number-sections --toc --lua-filter=pagebreak.lua --resource-path=. -o Project_Report.docx --reference-doc=reference.docx
```

Notes:

- Building the PDF straight from markdown (`pandoc -o x.pdf --pdf-engine=tectonic`) sometimes fails with "Image inclusion failed". Use the `.tex` route above.
- Write symbols such as ≈ and ≤ as math (`$\approx$`, `$\le$`). The LaTeX font has no glyph for them in plain text.
- Captions carry their own numbers ("Table 1. ...", "Figure 1. ..."). LaTeX's automatic numbering is switched off, so renumber by hand when you add or remove a table or figure.
- Column widths of a table follow the number of dashes in its separator row (`|:--|:------|`).

## 7. Open items before submission

1. Add names, roll numbers, supervisor and institute to the title page.
2. Complete references [15], [20], [22] and [24].
3. Confirm how the noisy open-source data was made (recorded with traffic, or noise added). The report says "a version with traffic noise".
4. Confirm which fault the faulty two-wheeler motor has. The report only says "a motor with a fault".
5. Apply the corrections from the review of the Telegram draft.

## 8. Other files in `docs/`

Working notes, not part of the final document:

| File | What it is |
|---|---|
| `docs/result.md` | Full results write-up for all four models, including logistic regression |
| `docs/content.md` | Notes on the effect of background noise, per model |
| `docs/preliminary.md` | Earlier "Preliminary Work" section for the paper |
| `docs/report_draft.md`, `docs/report_draft.docx` | First report draft (before the final layout) |
