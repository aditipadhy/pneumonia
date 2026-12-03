# AI-Based Pediatric Pneumonia Detection Using Chest X-Ray Images

An AI-driven medical image analysis project focused on detecting pneumonia from pediatric chest X-ray images using Convolutional Neural Networks (CNNs), image preprocessing, and hardware-oriented model optimization.

## Project Overview

Pneumonia is a respiratory infection that can be particularly serious in children. This project explores an automated approach to pneumonia classification using chest X-ray images and deep learning techniques.

The system processes chest X-ray images, extracts relevant visual patterns through a CNN-based architecture, and classifies images into two categories: **Normal** and **Pneumonia**.

The project also explores Binary Neural Networks (BNNs), patient-wise evaluation, and INT8 quantization as steps toward developing a computationally efficient, FPGA-friendly AI solution.

## Key Features

- **Image Preprocessing:** Grayscale conversion, contrast enhancement, noise reduction, and image resizing.
- **CNN-Based Classification:** A custom CNN architecture for binary classification of chest X-ray images.
- **Data Augmentation:** Controlled image transformations to improve model generalization.
- **Class Imbalance Handling:** Class weighting during model training.
- **Patient-Wise Evaluation:** Experiments designed to assess model performance using patient-level data splits.
- **Binary Neural Network Experiments:** Exploration of binary weights and activations to reduce computational complexity.
- **INT8 Quantization:** Quantization-related implementation for hardware-oriented model optimization.
- **FPGA-Oriented Design:** Investigation of techniques that can support efficient deployment on resource-constrained hardware.

## System Workflow

1. Input pediatric chest X-ray images.
2. Preprocess images through grayscale conversion, contrast enhancement, denoising, and resizing.
3. Train a CNN model using training and validation datasets.
4. Evaluate classification performance on test data.
5. Conduct patient-wise and BNN-based experiments.
6. Explore INT8 quantization for efficient model representation.
7. Work toward FPGA-compatible implementation and hardware validation.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Languages | Python, MATLAB |
| Deep Learning | CNN, Binary Neural Networks |
| Image Processing | MATLAB Image Processing, OpenCV |
| ML Framework | PyTorch |
| Numerical Computing | NumPy, Pandas |
| Model Optimization | INT8 Quantization |
| Hardware-Oriented Development | FPGA-oriented model optimization |

## Repository Structure

```text
pneumonia/
│
├── fig1_workflow_user.png
├── fig2_dataset_audit.png
├── fig3_architecture.png
├── fig6_resources.png
│
├── main_pneumonia.m
├── preprocessImage.m
├── step8_quantize_int8.m
│
├── run_bnn_experiment.py
├── run_patientwise_experiments.py
│
├── patientwise_metrics.csv
└── README.md
```

## Implementation Details

### 1. Image Preprocessing
- Convert input images into grayscale.
- Apply adaptive histogram equalization for contrast enhancement.
- Perform median filtering to reduce noise.
- Resize images to a consistent input dimension.
- Normalize pixel values.

### 2. CNN Model Development
A custom CNN architecture is implemented in MATLAB using convolutional layers, batch normalization, ReLU activation, max pooling, dropout, and a fully connected classification layer.

The model is trained using the Adam optimizer with validation-based monitoring.

### 3. Binary Neural Network Experiments
A PyTorch-based Binary Neural Network implementation explores binary weights and activations using a straight-through estimator approach. These experiments provide a comparison of computationally efficient model architectures.

### 4. Patient-Wise Evaluation
Patient-wise experiments are included to investigate model generalization across patient groups and reduce the risk of overly optimistic evaluation caused by patient-level data overlap.

### 5. INT8 Quantization
The project includes MATLAB-based INT8 quantization-related implementation as part of the exploration of hardware-friendly model optimization.

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/aditipadhy/pneumonia.git
cd pneumonia
```

### Python Environment

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the Python dependencies used by the experiments:

```bash
pip install numpy pandas torch opencv-python pillow
```

Run the Python experiments after configuring the required dataset paths and patient-wise split files:

```bash
python run_bnn_experiment.py
```

```bash
python run_patientwise_experiments.py
```

### MATLAB Setup

1. Install MATLAB.
2. Ensure the required Image Processing and Deep Learning toolboxes are available.
3. Configure the dataset directories.
4. Open `main_pneumonia.m` and run the script.

The expected dataset structure for the MATLAB pipeline is:

```text
dataset/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

## Project Status

The repository contains the software-side CNN pipeline, preprocessing implementation, and experimental work on BNNs, patient-wise evaluation, and INT8 quantization.

Further FPGA integration and physical hardware validation are part of the hardware deployment objectives.

## Future Scope

- Improve classification performance and model generalization.
- Optimize model size and computational requirements.
- Complete FPGA deployment and hardware-level validation.
- Evaluate inference latency and hardware resource utilization.
- Explore real-time medical image classification applications.

## Disclaimer

This project is developed for academic and research purposes. It is an experimental AI-based classification system and is not intended to replace professional medical diagnosis or clinical judgment.

## Author

**Aditi Padhy**

GitHub: [@aditipadhy](https://github.com/aditipadhy)

---

If you find this project interesting, feel free to explore the repository and its implementation.
