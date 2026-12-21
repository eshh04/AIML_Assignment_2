# Facial Expression Recognition Using Deep Learning

## PUSL3123 - Artificial Intelligence and Machine Learning

**Group 61 - Assessment 2**

## 1. Project Overview

This project implements a deep learning-based facial expression recognition system using the FER2013 dataset and PyTorch. The system includes dataset preparation, baseline CNN development, model improvement through ablation experiments, and real-time facial expression recognition using a webcam.

The best-performing model is integrated into an OpenCV-based webcam application that detects faces and displays predicted facial expression labels and confidence scores in real time.

## 2. Dataset

The FER2013 dataset contains 35,887 grayscale facial images with a resolution of 48 x 48 pixels.

| Expression | Original Training | Testing |
|---|---:|---:|
| Angry | 3,995 | 958 |
| Disgust | 436 | 111 |
| Fear | 4,097 | 1,024 |
| Happy | 7,215 | 1,774 |
| Neutral | 4,965 | 1,233 |
| Sad | 4,830 | 1,247 |
| Surprise | 3,171 | 831 |
| Total | 28,709 | 7,178 |

### Dataset Partitions

| Partition | Number of Images |
|---|---:|
| Training | 22,967 |
| Validation | 5,742 |
| Testing | 7,178 |
| Total | 35,887 |

The original training dataset is divided into training and validation subsets using an 80:20 stratified split with random seed 42. The original test dataset is kept separate for final evaluation.

### Preprocessing

- Grayscale conversion
- Image resizing to 48 x 48 pixels
- Tensor conversion
- Normalization using mean 0.5 and standard deviation 0.5
- Stratified training and validation splitting
- DataLoader creation

### Class Distribution

![Class Distribution](results/class_distribution.png)

## 3. Baseline CNN Architecture

The baseline convolutional neural network consists of three convolutional blocks followed by fully connected classification layers.

| Layer | Output Shape |
|---|---|
| Input | 1 x 48 x 48 |
| Conv2D + ReLU + MaxPooling | 32 x 24 x 24 |
| Conv2D + ReLU + MaxPooling | 64 x 12 x 12 |
| Conv2D + ReLU + MaxPooling | 128 x 6 x 6 |
| Flatten | 4,608 |
| Fully Connected + ReLU | 256 |
| Output Layer | 7 |

### Common Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 20 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Baseline Loss Function | CrossEntropyLoss |
| Batch Size | 64 |
| Random Seed | 42 |
| Image Size | 48 x 48 |
| Input Channels | 1 |
| Number of Classes | 7 |
| Normalization Mean | 0.5 |
| Normalization Std | 0.5 |

The common configuration is maintained across experiments wherever possible, except for the improvement strategy being investigated.

### Baseline CNN Results

| Metric | Result |
|---|---:|
| Best Validation Accuracy | 56.41% |
| Test Accuracy | 56.98% |
| Test Macro Precision | 56.05% |
| Test Macro Recall | 53.94% |
| Test Macro F1-score | 54.55% |

![Baseline Training Curves](results/baseline_training_curves.png)

![Baseline Confusion Matrix](results/baseline_confusion_matrix.png)

## 4. Model Improvement and Ablation Study

Five individual improvement strategies and one combined configuration were investigated.

| Model | Best Validation Accuracy | Change vs Ablation Baseline |
|---|---:|---:|
| Baseline | 55.83% | 0.00 pp |
| Dropout | 58.20% | +2.37 pp |
| Batch Normalization | 57.77% | +1.94 pp |
| Data Augmentation | 60.34% | +4.51 pp |
| Class Weights | 52.73% | -3.10 pp |
| Cosine Learning Rate | 56.03% | +0.20 pp |
| Combined Model | 53.48% | -2.35 pp |

Data augmentation achieved the highest validation accuracy and was selected as the final model.

The standalone baseline and ablation baseline were trained in separate runs. Ablation improvements are calculated using the baseline from the ablation experiment itself.

### Data Augmentation Techniques

- Random horizontal flipping with probability 0.5
- Random rotation within 10 degrees in either direction
- Random cropping with 4-pixel padding

Augmentation is applied only to training images. Validation and test images retain the standard preprocessing pipeline.

![Ablation Comparison](results/ablation_bar_comparison.png)

![Ablation Validation Curves](results/ablation_validation_curves.png)

## 5. Final Model Performance

The selected model is C_Augmentation.

| Metric | Result |
|---|---:|
| Best Epoch | 19 |
| Best Validation Accuracy | 60.34% |
| Test Accuracy | 60.55% |
| Test Macro Precision | 58.87% |
| Test Macro Recall | 56.57% |
| Test Macro F1-score | 57.26% |
| Test Weighted F1-score | 59.97% |

### Class-Level Test Performance

| Expression | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Angry | 0.5240 | 0.5010 | 0.5123 |
| Disgust | 0.6267 | 0.4234 | 0.5054 |
| Fear | 0.4233 | 0.3799 | 0.4004 |
| Happy | 0.7937 | 0.8371 | 0.8148 |
| Neutral | 0.5323 | 0.6415 | 0.5818 |
| Sad | 0.5157 | 0.4226 | 0.4645 |
| Surprise | 0.7053 | 0.7545 | 0.7291 |

![Final Model Confusion Matrix](results/ablation_best_confusion_matrix.png)

## 6. Real-Time Webcam Application

The webcam application uses OpenCV for face detection and the selected CNN model for facial expression classification.

The application performs the following operations:

1. Captures live webcam frames.
2. Converts frames to grayscale.
3. Detects faces using a Haar Cascade classifier.
4. Extracts and resizes detected faces to 48 x 48 pixels.
5. Converts and normalizes face images.
6. Performs CNN inference using the trained model.
7. Displays predicted expression labels and confidence scores.

The application loads the trained model and its configuration from the models directory.

## 7. Project Structure

```text
AIML_Assignment_2/
|-- data/
|   |-- train/
|   `-- test/
|-- models/
|   |-- best_model.pt
|   |-- best_model_config.json
|   `-- haarcascade_frontalface_alt.xml
|-- results/
|   |-- class_distribution.png
|   |-- baseline_classification_report.txt
|   |-- baseline_confusion_matrix.png
|   |-- baseline_history.csv
|   |-- baseline_training_curves.png
|   |-- ablation_bar_comparison.png
|   |-- ablation_best_confusion_matrix.png
|   |-- ablation_best_test_report.csv
|   |-- ablation_comparison.csv
|   |-- ablation_history.csv
|   |-- ablation_recall_per_class.csv
|   `-- ablation_validation_curves.png
|-- dataset.py
|-- baseline_cnn.py
|-- ablation_study.py
|-- model.py
|-- webcam_app.py
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## 8. Environment Setup

### Prerequisites

- Python 3.12
- Git
- Webcam
- Windows PowerShell for the commands below

### Clone the Repository

```powershell
git clone https://github.com/eshh04/AIML_Assignment_2.git
cd AIML_Assignment_2
```

Repository access is required while the repository is private.

### Create a Virtual Environment

```powershell
python -m venv .venv
```

### Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### Verify Dependencies

```powershell
python -m pip check
```

The project uses PyTorch, Torchvision, NumPy, Pandas, Matplotlib, Scikit-learn, Seaborn and OpenCV.

OpenCV version 4.13.0.92 is pinned for compatibility with the webcam face detection implementation.

### Dataset Setup

Download the provided FER2013 dataset separately and place the training and testing folders inside the data directory.

```text
data/
|-- train/
|   |-- angry/
|   |-- disgust/
|   |-- fear/
|   |-- happy/
|   |-- neutral/
|   |-- sad/
|   `-- surprise/
`-- test/
    |-- angry/
    |-- disgust/
    |-- fear/
    |-- happy/
    |-- neutral/
    |-- sad/
    `-- surprise/
```

The dataset and virtual environment are excluded from Git version control.

Run all commands from the project root directory.

## 9. Running the Project

### Dataset Preparation

```powershell
python dataset.py
```

The shared DataLoaders can be imported using:

```python
from dataset import train_loader, val_loader, test_loader
```

### Baseline CNN Training

```powershell
python baseline_cnn.py
```

### Ablation Study

```powershell
python ablation_study.py
```

Training may take considerable time depending on the available hardware.

**Warning:** Running the training scripts again may overwrite existing model checkpoints and experimental results. Back up the original outputs before starting new experiments.

### Real-Time Webcam Application

```powershell
python webcam_app.py
```

The trained model is already included in the repository. Retraining is not required to run the webcam application.

Ensure that the webcam is connected and accessible. Use adequate lighting and face the camera directly.

Press `q` while the webcam window is active to close the application.

## 10. Limitations

- The FER2013 dataset has an imbalanced class distribution.
- Fear and Sad expressions remain relatively difficult to classify.
- Low-resolution images limit the availability of detailed facial features.
- Webcam predictions may be affected by lighting, face orientation and image quality.
- Training results may vary across hardware and software environments.
- Predicted facial expression labels do not establish a person's actual emotional state.
- Displayed confidence scores are model outputs and are not guaranteed to be calibrated probabilities.

## 11. Team Responsibilities

| Member | Responsibility |
|---|---|
| Group Leader | Dataset Preparation, Project Coordination and Final Integration |
| Member 2 | Baseline CNN Development and Evaluation |
| Member 3 | Model Improvement and Ablation Study |
| Member 4 | Real-Time Webcam Application |

All members contribute to their respective report sections and the project demonstration.

## 12. Implementation Status

- [x] Dataset preparation
- [x] Image preprocessing
- [x] Training and validation splitting
- [x] DataLoader creation
- [x] Class distribution visualization
- [x] Baseline CNN development
- [x] Baseline model evaluation
- [x] Model improvement and ablation study
- [x] Final model selection
- [x] Real-time webcam application
- [x] GitHub integration
- [x] Local integration testing
- [x] Webcam functionality testing

## 13. Technologies Used

- Python
- PyTorch
- Torchvision
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Seaborn
- Visual Studio Code
- Git and GitHub

---

PUSL3123 - Artificial Intelligence and Machine Learning

Group 61 - Assessment 2