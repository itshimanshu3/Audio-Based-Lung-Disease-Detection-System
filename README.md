# PulmoNet: Respiratory Disease Screening from Lung Sounds (CNN-GRU)

PulmoNet classifies a lung sound recording into one of five classes: **asthma, COPD, bronchial disease, pneumonia, or healthy**. It turns each recording into a log-Mel spectrogram, uses convolution layers to pick up the spectral patterns of crackles and wheezes, and uses GRU layers to follow how those patterns change over the breathing cycle.

This was my M.Tech (IT) minor project at Delhi Technological University: *"A Sequential CNN-GRU Framework for Fast and Reliable Respiratory Disease Screening from Lung Sounds"*.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/itshimanshu3/Audio-Based-Lung-Disease-Detection-System/blob/main/pulmonet_cnn_gru.ipynb)

## Results

Validation set: 243 recordings (20% stratified split).

| Class | Precision | Recall | F1 | Recordings |
|---|---|---|---|---|
| Bronchial | 0.91 | 0.95 | 0.93 | 21 |
| Asthma | 0.84 | 0.90 | 0.87 | 58 |
| COPD | 0.90 | 0.96 | 0.93 | 80 |
| Healthy | 0.70 | 0.96 | 0.81 | 27 |
| Pneumonia | 0.97 | 0.61 | 0.75 | 57 |
| **Accuracy** | | | **0.86** | 243 |
| **Weighted avg** | 0.88 | 0.86 | **0.86** | 243 |

<p>
  <img src="results/confusion_matrix.png" width="48%" alt="Confusion matrix" />
  <img src="results/training_curves.png" width="48%" alt="Training and validation curves" />
</p>

Most classes are recognised well. The weak spot is **pneumonia recall (0.61)**: 22 of the 57 pneumonia recordings were predicted as healthy, asthma or COPD. For a screening tool, missed cases cost more than false alarms, so this is the first thing I would work on.

## Dataset

[Asthma Detection Dataset Version 2](https://www.kaggle.com/datasets/mohammedtawfikmusaed/asthma-detection-dataset-version-2) on Kaggle: 1,211 `.wav` lung sound recordings in five folders.

| COPD | Asthma | Pneumonia | Healthy | Bronchial |
|---|---|---|---|---|
| 401 | 288 | 285 | 133 | 104 |

The classes are imbalanced, so training uses class weights (the rarer classes count more in the loss).

## How it works

```
.wav recording
   │  resample to 16 kHz, mono; cut or zero-pad to 4 seconds
   ▼
log-Mel spectrogram  (128 Mel bands × 251 time frames, FFT 1024, hop 256, standardised)
   │
   ▼
3 convolution blocks  (32 → 64 → 128 filters; each: Conv2D 3×3 → BatchNorm → MaxPool 2×2 → Dropout)
   │  reshape so each time step is one feature vector
   ▼
GRU (128, returns sequence) → GRU (64)
   │
   ▼
Dense (64) → Dense (5, softmax)
```

**Why log-Mel spectrograms instead of MFCCs?** MFCCs compress the spectrum into a few coefficients, and fine frequency detail is lost. Crackles and wheezes show up as short, narrow-band events, so the fuller log-Mel picture keeps more of the information the model needs.

**Why CNN + GRU?** The convolution layers learn local time-frequency patterns, such as the shape of a wheeze. The GRU then reads those patterns in time order, which matters because breath sounds change across inspiration and expiration.

Model size: 971,653 parameters (971,205 trainable).

## Training

- Adam optimiser, learning rate 1e-3, categorical cross-entropy, batch size 16, up to 60 epochs
- Class weights to balance the five classes
- Early stopping on validation loss (patience 10, best weights restored)
- Learning rate halved when validation loss stops improving (patience 5)
- Features are cached to a `.npz` file, so re-runs skip the slow audio processing step
- Fixed random seed (42)

## Limitations

- **Recording-level split.** Recordings from the same patient can land in both the training and validation sets, which can make the scores look better than they would on new patients. The notebook already builds a `group_id` per patient (patient numbering restarts in each class folder, so the ID combines class and patient number). Switching to a patient-wise split on that ID is the stricter test.
- **One dataset, one split.** There is no separate test set and no cross-validation yet, so the numbers come from a single 243-recording validation split.
- **Fixed 4-second window.** Longer recordings are cut at 4 seconds, so later breathing cycles are not used.

## Run it

1. Open the notebook in Colab with the badge above.
2. Create a Kaggle API token (kaggle.com → Settings → API) and save it in Colab Secrets (the key icon in the left sidebar) as `KAGGLE_API_TOKEN`.
3. Run all cells. The notebook downloads the dataset through the Kaggle API, extracts features, trains the model and prints the report. A GPU runtime makes training faster but isn't required.

To run locally instead, install the packages in `requirements.txt` and replace the Colab Secrets cell with your own Kaggle setup.

## Stack

Python, TensorFlow / Keras, Librosa, scikit-learn, NumPy, Pandas, Matplotlib, Seaborn, Kaggle API.
