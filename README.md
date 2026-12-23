# Visual Incident Classification

**Can a small CNN distinguish smoke from fire and recognize road accidents?** This project trains a five-block convolutional network from scratch and lets you test it on an image or short video in Streamlit.

**[Try the live Streamlit demo ↗](https://ain-eye-of-the-city.streamlit.app/)** · [Run locally](#run-locally) · [Training notebook](train.ipynb) · [Course paper](docs/Eye_of_the_City.pdf) · [Streamlit source](app.py)

| Test accuracy | Macro F1 | Test images | Training images |
|:---:|:---:|:---:|:---:|
| **91.31%** | **0.897** | **11,142** | **16,000** |

**Project scope** · This standalone prototype covers one planned feature of the Detection Agent in **Ain Elmadina**, a multi-agent platform for urban monitoring. Integration is future work. Each prediction describes a whole scene and provides no bounding boxes.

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

## How the Streamlit demo works

The [hosted interface](https://ain-eye-of-the-city.streamlit.app/) lets you sample a frame every **0.25–2 seconds** (default **0.5 seconds**) with a limit of 240 sampled frames per clip. The local app in this repository uses a fixed 0.5-second interval. The diagram shows the default path.

```mermaid
flowchart TD
    I[Image] --> R[Resize RGB to 128 × 128]
    V[Short video] --> S[Sample every 0.5 seconds]
    S --> R
    R --> C[Five convolution blocks]
    C --> P[Four softmax scores per frame]
    P -->|Image| A[Top label and scores]
    P -->|Video| B[Most frequent label and vote counts]
```

The four labels are **Fire**, **Smoke**, **Accident** and **Normal**. For example, if a clip produces six Smoke votes and four Fire votes, the app returns Smoke. Short events can disappear between samples or lose the vote.

## Run locally

Use a fresh Python environment. From the repository root run

```bash
python -m pip install -r requirements.txt
jupyter lab train.ipynb
```

Run the notebook through Part 7a to create **ain_cnn_simple.keras** beside **app.py**. The datasets and trained weights are excluded. If using Colab, download the saved model and place it alongside the app locally. Then run

```bash
python -m streamlit run app.py
```

Upload a JPG or PNG image, or a short MP4, MOV or AVI clip. The app samples roughly two frames per second and returns the most frequent label.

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

Mohamed Elkasas · Seif Aldeen Mohamed · Mohamed Alaa Amer · Youssef Ibrahim · Molham Ahmed · Nada Hossam · Rahma Ahmed

Deep Learning course, Faculty of Artificial Intelligence, Egyptian Russian University. Supervised by Dr. Amr Ibrahim.
