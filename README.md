# Multimodal Melanoma Detection Pipeline

This repository contains a machine learning and deep learning pipeline designed to classify skin lesions as malignant (melanoma) or benign. The pipeline integrates two modalities: clinical tabular metadata and dermoscopic image data. It implements data preprocessing, domain-specific feature engineering, class imbalance remediation, deep learning for image classification, and multimodal late fusion.

---

## Repository Structure

The project is organized into Jupyter notebooks, each addressing a specific stage of the machine learning pipeline:

1. **`eda&fe.ipynb` (Exploratory Data Analysis & Feature Engineering)**
   - Implements data cleaning, datatype casting, and missing value imputation.
   - Performs statistical visualizations and dimensionality reduction using Principal Component Analysis (PCA), KMeans clustering, and t-SNE.
   - Defines the baseline feature engineering classes.

2. **`tabular_model.ipynb` (Tabular Modeling)**
   - Preprocesses patient metadata and clinical observations.
   - Engineers domain-specific features and patient-level aggregated statistics.
   - Trains LightGBM, XGBoost, and PyTorch-TabNet classifiers.
   - Addresses class imbalance using downsampling and Synthetic Minority Over-sampling Technique (SMOTE).
   - Validates models using patient-grouped cross-validation.

3. **`cnn_model.ipynb` (Deep Learning Image Modeling)**
   - Loads and decodes raw image bytes from HDF5 archives.
   - Implements image augmentations and a balanced batch generator (60% positive, 40% negative).
   - Builds a custom MobileNetV2 architecture featuring combined Global Average Pooling and Global Max Pooling.
   - Trains the network in two stages: head-only training followed by top-layer backbone fine-tuning.

4. **`integrated_model.ipynb` (Multimodal Late Fusion)**
   - Combines the tabular voting classifier (LightGBM + XGBoost) and the pre-trained CNN.
   - Decodes images from the HDF5 database and processes metadata.
   - Ensembles predictions using a late-fusion averaging strategy.
   - Evaluates the joint system on the target clinical metric.

5. **`requirements.txt` (Dependencies)**
   - Contains the required Python packages, including PyTorch, PyTorch-TabNet, LightGBM, XGBoost, CatBoost, Optuna, and Imbalanced-Learn.

---

## Setup and Installation

### Prerequisites
Ensure Python 3.8 or higher is installed on the system.

### Environment Installation
1. Clone the repository to the local machine.
2. Create a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install the required dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## Data Inputs

The pipeline requires two primary data structures:
- **Tabular Metadata (`subject_data.csv`)**: Contains patient demographics (age, sex), anatomical site locations, and objective clinical measurements of the lesion (such as 3D coordinates, color channel statistics, and boundary eccentricity).
- **Image Archive (`images.hdf5`)**: An HDF5 database storing raw JPEG image bytes of the skin lesions, indexed by their unique ISIC identification keys (`isic_id`).

---

## Performance Evaluation Metric

The pipeline is evaluated using a clinical metric: **Partial Area Under the ROC Curve (pAUC) above a True Positive Rate (TPR) threshold of 0.80**.

> [!NOTE]
> In clinical melanoma screening, maintaining high sensitivity (TPR >= 0.80) is critical to ensure that malignant cases are not missed. The pAUC metric measures the area under the ROC curve only in the region where the TPR is between 0.80 and 1.00. This focuses model optimization on the high-sensitivity operating region, reducing false positives where it matters most.

$$\text{pAUC Score} = \frac{\text{AUC}_{\text{TPR} \ge 0.80} - 0.5 \times (1 - 0.80)^2}{1 - 0.80}$$

The score is normalized to range from 0.0 (random performance in the region of interest) to 1.0 (ideal classification).

---

## Detailed Architecture

For a detailed breakdown of the mathematical formulations, clinical justifications of engineered features, neural network pooling layers, and fusion mechanisms, refer to [ARCHITECTURE.md](file:///Users/ten/Documents/KDAG-Intra-Hackathon-main/ARCHITECTURE.md).
