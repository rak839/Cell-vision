# CellVision: Deep Learning-Based Cell Segmentation in Microscopy Images

## Overview

CellVision is a computer vision and machine learning project focused on automated cell segmentation in microscopy images.

The project explores traditional image processing techniques and deep learning approaches to identify cell regions in microscopy images. It uses the LIVECell dataset, with experiments focused on the A172 cell type.

The main objective is to investigate how effectively different segmentation approaches can identify cell regions and how a U-Net model performs on unseen microscopy images.

## Objectives

- Explore and analyse microscopy image data.
- Perform image preprocessing and cell segmentation using OpenCV.
- Compare traditional segmentation techniques.
- Implement and train a U-Net-based segmentation model.
- Evaluate segmentation performance using quantitative metrics.
- Investigate model errors and segmentation limitations.

## Dataset

**LIVECell Dataset**

The project uses the LIVECell dataset, a publicly available microscopy image dataset.

- Dataset: LIVECell
- Cell type selected: A172
- Data: Training, validation and test images
- Annotations: COCO-format annotations

Dataset source: https://sartorius-research.github.io/LIVECell/

The dataset is not included in this repository. Please download it from the official source and organise the images and annotations according to the project directory structure. Check the dataset licence and terms before redistribution.

## Methodology

### 1. Image Exploration and Preprocessing

- Load microscopy images.
- Convert images to grayscale.
- Apply Gaussian blurring.
- Explore image properties and annotations.

### 2. Traditional Computer Vision

OpenCV-based segmentation experiments include:

- Otsu thresholding
- Adaptive thresholding
- Morphological operations
- Watershed segmentation
- Contour-based cell detection

### 3. Deep Learning-Based Segmentation

A U-Net architecture is implemented using PyTorch.

The model contains:
- Encoder blocks
- Bottleneck layer
- Decoder blocks
- Skip connections
- Final segmentation output layer

The model is trained using annotated microscopy images to predict cell regions.

### 4. Model Evaluation

The project uses the following evaluation metrics:

- Dice coefficient
- Intersection over Union (IoU)
- Precision
- Recall

Validation data is used for threshold selection, while the test dataset is reserved for independent evaluation.

### 5. Error Analysis

The project investigates segmentation errors, including:

- False-positive predictions
- False-negative predictions
- Difficult segmentation examples
- Variation in performance across test images

## Project Structure

```text
computer-vision/
│
├── data/
│   ├── annotations/
│   │   └── A172/
│   └── images/
│
├── results/
│   ├── unet/
│   ├── final_evaluation/
│   ├── test_evaluation/
│   ├── error_analysis/
│   ├── improved_segmentation/
│   └── instance_evaluation/
│
├── cell_detection.py
├── evaluate_opencv.py
├── evaluate_instances.py
├── final_evaluation.py
├── improve_segmentation.py
├── inspect_annotations.py
├── train_unet.py
├── unet_model.py
├── test_evaluation.py
├── error_analysis.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Technologies Used

- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- PyTorch
- Scikit-learn

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd computer-vision
```

Install dependencies:

```bash
py -m pip install -r requirements.txt
```

Download the LIVECell dataset and arrange the files in the `data/` directory.

## Running the Project

Run the scripts from the project root directory:

```bash
py cell_detection.py
py inspect_annotations.py
py evaluate_opencv.py
py improve_segmentation.py
py evaluate_instances.py
py train_unet.py
py final_evaluation.py
py test_evaluation.py
py error_analysis.py
```

Run evaluation scripts only after their required model checkpoints and preceding results have been generated.

## Results

The project generates:

- Segmentation masks
- Cell detection visualisations
- Ground-truth comparisons
- Training curves
- Validation and test evaluation metrics
- Error analysis visualisations

Quantitative results will be documented here after the final evaluation and verification of the experimental pipeline.

## Current Limitations

- The initial U-Net implementation performs binary semantic segmentation rather than dedicated instance segmentation.
- Touching or overlapping cells may be difficult to separate.
- Model performance may vary with image characteristics.
- Further experiments are required to investigate generalisation and improve segmentation quality.

## Future Work

- Improve segmentation of overlapping cells.
- Investigate performance under different cell-density conditions.
- Explore instance segmentation approaches.
- Experiment with alternative deep learning architectures.
- Investigate methods for improving segmentation accuracy and generalisation.

## Acknowledgements

The project uses the LIVECell dataset. Credit and acknowledgement belong to the original dataset creators.

## Author

Rakshitha R

B.Tech Computer Science and Engineering

---

**Project:** CellVision  
**Domain:** Computer Vision | Deep Learning | Computational Biology
