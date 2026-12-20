# 🧠 NADE Beyond Pictures: Text & Speech (PyTorch)

This project implements a **Neural Autoregressive Distribution Estimator (NADE)** from scratch in **PyTorch**, extending it beyond traditional image tasks (like MNIST) to **Text** 📝 and **Speech** 🎙️ data. 

By converting both text messages and audio recordings into binary (`0/1`) vectors, the exact same autoregressive architecture learns data distributions, generates new samples, and detects anomalies using the **surprise score** (mean binary cross-entropy loss).

---

## 📋 Project Overview

### 📝 Part A: Text — SMS Spam Detection (`NADE(D=100, H=50)`)
- **Dataset:** `ucirvine/sms_spam` (Hugging Face) — 5,574 SMS messages (4,827 normal, 747 spam).
- **Preprocessing:** Extracts the top 100 most frequent words across messages. Each SMS is encoded as a 100-dimensional binary vector (`1` = word present, `0` = absent).
- **Training:** Trained exclusively on 80% of the **normal (ham)** messages for 15 epochs.
- **Evaluation:** 
  - Generates 10 synthetic SMS word-sets.
  - Compares the surprise distribution of normal test messages vs. unseen spam messages.
  - Highlights the top 10 words significantly more common in spam.

### 🎙️ Part B: Speech — Spoken Digits (`NADE(D=512, H=50)`)
- **Dataset:** `mteb/free-spoken-digit-dataset` (Hugging Face) — 3,000 recordings of digits `0`–`9` (2,700 train, 300 test).
- **Preprocessing:** Uses `librosa` to trim silence, compute a Mel spectrogram (`n_mels=16`, `32` time steps), convert to dB, and binarize (`1` if louder than `-30 dB`, else `0`), flattening each recording into a 512-dimensional vector.
- **Training:** Trained for 30 epochs (targeting surprise ≈ 0.20, down from ≈ 0.693 untrained).
- **Evaluation:** 
  - Visualizes generated speech spectrograms alongside real samples.
  - Tests robustness by comparing the average surprise of **real**, **backwards (time-flipped)**, and **upside-down (pitch-flipped)** audio spectrograms.

### 💡 Part C: Reflection
Includes analysis comparing what a single "pixel" represents across MNIST, Text, and Speech, as well as the information lost during binarization (e.g., word order, frequency, continuous loudness).

---

## 🛠️ Technologies Used
- 🐍 **Python** & **Google Colab**
- 🔥 **PyTorch** (Custom NADE implementation with Adam optimizer)
- 🤗 **Hugging Face `datasets`**
- 🎵 **Librosa** (Audio preprocessing & Mel spectrograms)
- 📊 **NumPy** & **Matplotlib**

## 🚀 How to Run
1. Open the notebook (`nade-beyond-pictures.ipynb`) in **Google Colab** or **Jupyter Notebook**.
2. Install dependencies if needed:
   ```bash
   pip install datasets librosa torch matplotlib numpy

## 👥 Authors
Nouran Essam  — Lead: Part A (Text / SMS Spam Detection) & Part C

Nagham Wael — Lead: Part B (Speech / Spoken Digits) & Part C  
