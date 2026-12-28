
# Breast Cancer Classification Using Artificial Neural Network (ANN)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange)
![Keras](https://img.shields.io/badge/Keras-ANN-red)
![Status](https://img.shields.io/badge/Project-Completed-success)

## Project Overview

This project implements an Artificial Neural Network (ANN) for breast cancer classification using the Breast Cancer Wisconsin Diagnostic dataset.

The model classifies tumors into two categories:

- **Benign (1)** - Non-cancerous tumor.
- **Malignant (0)** - Cancerous tumor.

The project uses TensorFlow and Keras to build, train, and evaluate a deep learning model for binary classification.

## Objectives

- Understand the fundamentals of Artificial Neural Networks.
- Perform data preprocessing and feature scaling.
- Build an ANN model using TensorFlow and Keras.
- Train the model using the training dataset.
- Evaluate model performance using classification metrics.
- Visualize model accuracy and confusion matrix.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Dataset Information

**Dataset:** Breast Cancer Wisconsin Diagnostic Dataset

The dataset is loaded using Scikit-learn's built-in dataset loader.

| Attribute | Description |
|---|---|
| Total Records | 569 |
| Input Features | 30 |
| Target Classes | 2 |
| Problem Type | Binary Classification |

### Target Classes

| Label | Diagnosis |
|---|---|
| 0 | Malignant |
| 1 | Benign |

## Project Workflow

1. Import required Python libraries.
2. Load the breast cancer dataset.
3. Perform exploratory data analysis.
4. Separate input features and target variables.
5. Split the dataset into training and testing sets.
6. Apply feature scaling using StandardScaler.
7. Build the Artificial Neural Network.
8. Compile the model.
9. Train the model.
10. Evaluate model performance.
11. Visualize the results.

## ANN Architecture

The Artificial Neural Network consists of the following layers:

| Layer | Neurons | Activation Function |
|---|---:|---|
| Input Layer | 30 | - |
| Hidden Layer 1 | 16 | ReLU |
| Hidden Layer 2 | 8 | ReLU |
| Output Layer | 1 | Sigmoid |

### Model Configuration

- **Optimizer:** Adam
- **Loss Function:** Binary Crossentropy
- **Epochs:** 30
- **Batch Size:** 16
- **Validation Split:** 20%

## Evaluation Metrics

The model is evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Training and Validation Accuracy

## Project Structure

```text
brestcancerANN/
│
├── main.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sureshbabu2006/Breast-Cancer-Classification-using-ANN.git
```

### 2. Navigate to the Project Directory

```bash
cd brestcancerANN
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Project

```bash
python main.py
```

## Output

The program displays:

- Dataset information and shape.
- ANN model architecture.
- Training progress.
- Testing accuracy and loss.
- Precision, Recall and F1-Score.
- Confusion Matrix.
- Classification Report.

### Generated Visualizations

The project generates the following graphical outputs:

- `training_accuracy.png`
- `confusion_matrix.png`

## Learning Outcomes

- Understanding Artificial Neural Networks.
- Implementing binary classification using deep learning.
- Understanding activation functions such as ReLU and Sigmoid.
- Applying feature scaling techniques.
- Training and evaluating deep learning models.
- Understanding classification performance metrics.

## Future Improvements

- Experiment with different ANN architectures.
- Apply hyperparameter tuning.
- Compare ANN performance with traditional machine learning algorithms.
- Develop a web application for interactive predictions.

## Disclaimer

This project is developed for educational purposes only. It is not intended for actual medical diagnosis or clinical decision-making.

## Author

**Suresh Babu E**

B.E. Computer Science and Engineering

---

⭐ If you find this project useful, consider giving the repository a star!
