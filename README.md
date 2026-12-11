# FDLE · Foundations of Deep Learning for Engineering (UPC)

Student material for the second part of the course (convolutional networks and later sessions). Lecturer: Santiago Alférez.

| Session | Notebook (Colab) | Slides | Files |
|---|---|---|---|
| S1 · Convolutional networks I (6 Nov 2026) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/santialferez/FDLE/blob/main/S1_CNN/S1_CNN_STUDENT.ipynb) | [S1 slides](https://santialferez.github.io/FDLE/S1_CNN/S1_CNN.html) | [S1_CNN/](S1_CNN/) |
| S2 · Convolutional networks II (20 Nov 2026) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/santialferez/FDLE/blob/main/S2_CNN/S2_CNN_STUDENT.ipynb) | [S2 slides](https://santialferez.github.io/FDLE/S2_CNN/S2_CNN.html) · [code explained step by step](https://santialferez.github.io/FDLE/S2_CNN/S2_CNN_code_companion.html) | [S2_CNN/](S2_CNN/) |
| S3 · Sampling, Cross-Validation & Intro to RNNs (27 Nov 2026) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/santialferez/FDLE/blob/main/S3_Sampling_RNN/S3_Sampling_RNN_STUDENT.ipynb) | [S3 slides](https://santialferez.github.io/FDLE/S3_Sampling_RNN/S3_Sampling_RNN.html) | [S3_Sampling_RNN/](S3_Sampling_RNN/) |
| S4 · Attention & the Transformer Encoder (4 Dec 2026) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/santialferez/FDLE/blob/main/S4_Transformers1/S4_Transformers1_STUDENT.ipynb) | [S4 slides](https://santialferez.github.io/FDLE/S4_Transformers1/S4_Transformers1.html) | [S4_Transformers1/](S4_Transformers1/) |
| S5 · Transformer Decoders, LLMs & Multimodality (11 Dec 2026) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/santialferez/FDLE/blob/main/S5_Transformers2/S5_Transformers2_STUDENT.ipynb) | [S5 slides](https://santialferez.github.io/FDLE/S5_Transformers2/S5_Transformers2.html) · [code explained step by step](https://santialferez.github.io/FDLE/S5_Transformers2/S5_Transformers2_code_companion.html) | [S5_Transformers2/](S5_Transformers2/) |

## Course helper library (`fdle`)

Starting in S3, the notebooks use the lightweight `fdle` helper package in this repository (`fdle.fit`, `fdle.cross_validate`, `fdle.bootstrap_ci`, `fdle.SimpleVocab`, `fdle.ResultsTable`, `fdle.show_source`). Cell `S3·0` installs it automatically in Colab:

```bash
pip install -q git+https://github.com/santialferez/FDLE.git
```

## How to use the notebooks

1. Click the Colab badge. The notebook opens in Google Colab (any Google account works).
2. Runtime → Change runtime type → **T4 GPU**.
3. File → Save a copy in Drive if you want to keep your work.
4. S1: run cell A0 first (it downloads the data), then follow the slides. S2: run the setup cell S2·0 first, then start with the warm-up. S3: run cell S3·0 first (it installs `fdle` and caches CIFAR-10 and IMDB), then follow the slides. S4: open Colab at the start of Lab 1 and run cell S4·0 first (it installs `fdle` and caches IMDB). S5: open Colab at the start of Lab 1 and run cell S5·0 first (it installs `fdle` 0.2.0 and loads Holmes and FashionMNIST).

S2 and S5: the code companion explains every cell of the notebook, with diagrams and a hint for every blank (no solutions).

Nothing in the notebooks is graded.
