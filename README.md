# Facial Expression Recognition Using Deep Learning

## PUSL3123 - Artificial Intelligence and Machine Learning
Group 61 - Assessment 2

## Project Overview

This project aims to develop a facial expression recognition
system using deep learning and the FER2013 dataset.

## Dataset

The FER2013 dataset contains 35,887 grayscale facial images
with a resolution of 48 x 48 pixels.

The seven expression classes are:

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

## Dataset Partitions

| Dataset | Number of Images |
|---------|-----------------:|
| Training | 22,967 |
| Validation | 5,742 |
| Testing | 7,178 |
| Total | 35,887 |

The original training dataset is divided into training
and validation subsets using an 80:20 stratified split.
The original testing dataset is kept separate for final evaluation.

## Preprocessing

- Grayscale conversion
- Image resizing to 48 x 48 pixels
- Tensor conversion
- Normalization using mean 0.5 and standard deviation 0.5

## Dataset Configuration

- Image size: 48 x 48
- Input channels: 1
- Number of classes: 7
- Batch size: 64
- Split random seed: 42
- Validation ratio: 0.2

## Project Structure

```text
AIML_Assignment_2/
├── data/
│   ├── train/
│   └── test/
├── models/
├── results/
├── dataset.py
├── baseline_cnn.py
├── ablation_study.py
├── webcam_app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Environment Setup

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Download the provided FER2013 dataset separately and place
the training and testing folders inside the data directory.

Run all commands from the project root directory.

## Running the Dataset Pipeline

```powershell
python dataset.py
```

## Using the DataLoaders

```python
from dataset import train_loader, val_loader, test_loader
```

## Class Distribution

![Class Distribution](results/class_distribution.png)

## Team Responsibilities

| Member | Responsibility |
|--------|----------------|
| Group Leader | Dataset Preparation and Final Integration |
| Member 2 | Baseline CNN Development |
| Member 3 | Model Improvement and Ablation Study |
| Member 4 | Real-Time Webcam Application |

## Project Status

- [x] Dataset preparation
- [x] Image preprocessing
- [x] Training and validation split
- [x] DataLoader creation
- [x] Sample batch verification
- [x] Class distribution visualization
- [ ] Baseline CNN development
- [ ] Model improvement and ablation study
- [ ] Real-time webcam application
- [ ] Final integration and evaluation

## Common Training Configuration

The following training settings have been agreed upon by all group members to ensure consistent and fair comparisons between the baseline CNN and ablation experiments.

| Parameter | Value |
|-----------|-------|
| Epochs | 20 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |
| Batch Size | 64 |
| Random Seed | 42 |
| Image Size | 48 x 48 |
| Input Channels | 1 |
| Number of Classes | 7 |
| Normalization Mean | 0.5 |
| Normalization Std | 0.5 |

### Experimental Guidelines

- Use the same training, validation and testing partitions.
- Use consistent training settings across all experiments.
- Change only the selected improvement strategy in each ablation experiment wherever possible.
- Use validation results for model selection.
- Keep the test dataset separate for final evaluation.
- Record all experimental settings and performance metrics.
- Apply consistent random seeds for reproducibility.