# Ain Elmadina | Visual Incident Classifier

**A standalone prototype for one feature of Ain Elmadina’s Detection Agent.**

**Can a small CNN distinguish smoke from fire and recognize road accidents?** This project trains a five-block convolutional network from scratch and lets you test it on an image or short video in Streamlit.

[العربية](README.ar.md) · [Companion Streamlit demo](https://ain-eye-of-the-city.streamlit.app/) · [Streamlit screenshots](#streamlit-ui-screenshots) · [Quick start](#quick-start) · [Project guide](#project-guide) · [Training notebook](train.ipynb) · [Course paper](docs/Eye_of_the_City.pdf)

| Test accuracy | Macro F1 | Test images | Training images |
|:---:|:---:|:---:|:---:|
| **91.31%** | **0.897** | **11,142** | **16,000** |

**Project scope** · This standalone prototype covers one planned feature of the Detection Agent in **Ain Elmadina**, a multi-agent platform for urban monitoring. Integration is future work. Each prediction describes a whole scene and provides no bounding boxes.

## Streamlit UI screenshots

Captured from the [latest hosted AIN demo](https://ain-eye-of-the-city.streamlit.app/), maintained in [Nada Hossam’s project repository](https://github.com/Noga-66/AI-Based-Fire-and-Accident-Detection-and-Analysis-System). The local app in this repository has a different layout.

### Hosted dashboard

![The deployed AIN dashboard with its radar illustration, model summary and upload panel](docs/ain-live-dashboard.webp)

### Image classification example

![The hosted demo classifies a real wildfire photograph as Fire with a model score of 99.9 percent](docs/ain-live-prediction.webp)

Photo: [*Elk Bath* by John McColgan, U.S. Forest Service (public domain)](https://commons.wikimedia.org/wiki/File:Deerfire.jpg). The displayed score is the model’s output for this image, not its overall accuracy.

### Model evaluation

![The deployed dashboard’s About the model and evaluation panel with held-out results for all four classes](docs/ain-model-evaluation-panel.webp)

## What the model gets right and where it struggles

![Precision and recall for the four scene classes](results/precision-recall.png)

The model recognized **3,454 of 3,500 fire images**. Accident alerts need more scrutiny. The classifier caught 928 of 1,014 accidents, but **357 normal scenes** also triggered accident predictions. Improving that distinction is the next priority before considering live alerts.

<details>
<summary>Inspect the confusion matrix and class scores</summary>

Rows show true labels. Columns show predictions. The scores below apply to still images. Video accuracy has not been measured separately.

| Class | Precision | Recall | F1 | Images |
|---|---:|---:|---:|---:|
| Fire | 0.906 | 0.987 | 0.945 | 3,500 |
| Smoke | 0.954 | 0.942 | 0.948 | 2,444 |
| Accident | 0.706 | 0.915 | 0.797 | 1,014 |
| Normal | 0.968 | 0.834 | 0.896 | 4,184 |

![Confusion matrix](results/confusion-matrix.png)

</details>

## Try the demo

Open the [companion Streamlit dashboard](https://ain-eye-of-the-city.streamlit.app/) for an online preview maintained in the [reference project](https://github.com/Noga-66/AI-Based-Fire-and-Accident-Detection-and-Analysis-System). It is separate from this repository’s local app; the screens and available controls can differ.

In this repository’s app, upload a JPG or PNG, or a short MP4, MOV or AVI. Pick a video sampling interval (0.5 seconds by default) and select **Analyze scene**.

| Input | What you’ll see |
|---|---|
| Image | One predicted class and all four model scores |
| Video | Votes across up to 240 sampled frames, a time selector to inspect any sampled prediction, and a downloadable CSV timeline |

The four labels are **Fire**, **Smoke**, **Accident** and **Normal**. If 15 of 20 samples are classified as Normal, the video summary shows Normal with 75% of the frame votes. That percentage is **not** a probability or a video accuracy score. Inspect the timeline for brief events and ties. Changing the sampling interval requires rerunning analysis; moving the result time selector does not.

```mermaid
flowchart TD
    I[Image] --> R[Resize RGB to 128 × 128]
    V[Short video] --> S[Sample at selected interval]
    S --> R
    R --> C[Five convolution blocks]
    C --> P[Four softmax scores per frame]
    P -->|Image| A[Top label and scores]
    P -->|Video| B[Vote counts and timestamped predictions]
```

## Quick start

The trained weights and datasets are **not bundled**. To generate the required model, use the [training notebook](train.ipynb) locally or in Colab. Run it through **Part 7a** and put the resulting `ain_cnn_simple.keras` next to `app.py`. You only need to train or obtain a compatible trusted copy of the model once. To explore without training, use the companion demo above.

### Run locally

Clone or download the full repository and open its folder. The steps below target Python 3.12.

**Windows:** Double-click [Run_Windows.bat](Run_Windows.bat). It creates `.venv` if needed, installs the requirements, and runs the app locally. The first install needs internet access. Or run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost
```

**macOS / Linux:**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.address localhost
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`). Press **Ctrl+C** to stop it. To run the training notebook in the same environment, use its Python executable with `-m jupyterlab train.ipynb`. If a video will not decode, try a short H.264 MP4.

## Project guide

| File | Purpose |
|---|---|
| [app.py](app.py) | Streamlit upload, analysis controls, charts and CSV export |
| [engine.py](engine.py) | RGB preprocessing, frame sampling, model inference and tallying votes |
| [train.ipynb](train.ipynb) | Data preparation, CNN training, evaluation and model export |
| [requirements.txt](requirements.txt) · [Run_Windows.bat](Run_Windows.bat) | Dependencies and Windows launcher |
| [results/](results/) · [Course paper](docs/Eye_of_the_City.pdf) | Evaluation figures and research context |

The input is 128 × 128 RGB, and the output order is **Fire, Smoke, Accident, Normal**. The CNN rescales input internally; do not divide pixels by 255 a second time. This is a scene classifier, not a detector with bounding boxes or an emergency monitoring system.

## Training design

| Stage | Implementation |
|---|---|
| Input | 128 × 128 RGB pixels rescaled to [0, 1] |
| Augmentation | Horizontal flips, small rotations and contrast changes during training |
| Feature extraction | 3 × 3 convolutions with 32, 64, 128, 256 and 256 filters, batch normalization and four max-pooling steps |
| Classifier | Global average pooling, 128 ReLU units, 50% dropout and four softmax outputs |
| Optimization | Adam at 0.001, sparse categorical cross-entropy, batch size 32 |
| Model selection | Restore the lowest validation loss after three epochs without improvement |

![Training and validation accuracy and loss over 14 epochs](results/learning-curves.png)

Training accuracy kept climbing while validation loss fluctuated. The notebook restores the best validation weights instead of keeping the last epoch.

### Data and reproducibility

KaggleHub downloads version 3 of the [road dataset](https://www.kaggle.com/datasets/nardengerges/accident-no-accident-detection) and [forest dataset](https://www.kaggle.com/datasets/amerzishminha/forest-fire-smoke-and-non-fire-image-dataset). The CNN trains from scratch on 4,000 images per class at 128 × 128 pixels with augmentation and early stopping.

The notebook indexes 73,618 images. It reserves 9,372 for validation, caps the training sample at 16,000 and excludes two invalid test files. The remaining training pool is unused. Potential near-duplicates across splits may inflate the reported results. An independent evaluation on new camera locations would help measure generalization.

## Team

This is a collaborative course project. The [companion dashboard by Nada Hossam](https://github.com/Noga-66/AI-Based-Fire-and-Accident-Detection-and-Analysis-System) inspired the documentation layout and video workflow in this repository. The linked dashboard is distinct from the local implementation here.

Mohamed Elkasas · Seif Aldeen Mohamed · Mohamed Alaa Amer · Youssef Ibrahim · Molham Ahmed · Nada Hossam · Rahma Ahmed

Deep Learning course, Faculty of Artificial Intelligence, Egyptian Russian University. Supervised by Dr. Amr Ibrahim.
