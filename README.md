# Sine Wave Regression with PyTorch

This project demonstrates how to build a **regression neural network** using **PyTorch** to approximate a mathematical sine wave. Rather than classifying data into categories, the model learns to predict continuous values, making it an excellent introduction to regression problems in deep learning.

The project was created while learning the fundamentals of neural networks, optimization, regularization, and regression evaluation.

---

# Project Overview

The model learns the mathematical relationship between an input value **x** and its corresponding **sin(x)** output.

Unlike image classification or language detection, this project focuses on **function approximation**, one of the most common regression tasks in machine learning.

---

# Features

* Neural network regression using PyTorch
* Automatic train/validation split
* Adam optimizer
* Mean Squared Error (MSE) loss
* Dropout regularization
* R² (Coefficient of Determination) evaluation
* Visualization of predictions against the true sine curve
* Reproducible dataset shuffling

---

# Dataset

The project uses the synthetic sine wave dataset provided by the **Neural Networks from Scratch (NNFS)** library.

Each sample contains:

```text id="e3s4q7"
Input (x)

↓

Target (sin(x))
```

Since the dataset is generated mathematically, it contains no noise and provides an excellent benchmark for regression models.

---

# Model Architecture

The neural network is composed entirely of fully connected layers.

```text id="gphh2n"
Input (1)
      │
      ▼
Linear (64)
      │
      ▼
ReLU
      │
      ▼
Dropout (20%)
      │
      ▼
Linear (64)
      │
      ▼
ReLU
      │
      ▼
Dropout (20%)
      │
      ▼
Linear (1)
      │
      ▼
Predicted Value
```

---

# Training Process

The training pipeline consists of:

1. Generate the sine wave dataset.
2. Shuffle the data.
3. Split the dataset into training and validation sets.
4. Train the neural network using backpropagation.
5. Evaluate performance using the validation set.
6. Compute the final regression metrics.
7. Visualize the learned function.

---

# Technologies Used

* Python
* PyTorch
* NumPy
* Matplotlib
* Neural Networks from Scratch (NNFS)

---

# Hyperparameters

| Parameter      |              Value |
| -------------- | -----------------: |
| Hidden Layers  |                  2 |
| Hidden Neurons |                 64 |
| Activation     |               ReLU |
| Dropout        |                20% |
| Optimizer      |               Adam |
| Learning Rate  |               0.01 |
| Loss Function  | Mean Squared Error |
| Epochs         |             10,001 |
| Output Neurons |                  1 |

---

# Evaluation Metrics

Unlike classification tasks, regression models cannot use traditional accuracy.

This project evaluates performance using:

## Mean Squared Error (MSE)

Measures the average squared difference between predictions and target values.

Lower values indicate better performance.

---

## R² Score (Coefficient of Determination)

Measures how well the model explains the variance of the target values.

Interpretation:

|   R² Score | Meaning            |
| ---------: | ------------------ |
|       1.00 | Perfect prediction |
|      0.90+ | Excellent fit      |
|  0.70–0.90 | Good fit           |
| Below 0.50 | Poor fit           |

---

# Training Output

During training the program prints:

* Training Loss
* Validation R² Score

Example:

```text id="l0z77g"
Epoch     0 | Train Loss: 0.5031 | Val R² Accuracy: 12.46%
Epoch  1000 | Train Loss: 0.0218 | Val R² Accuracy: 96.14%
Epoch  2000 | Train Loss: 0.0115 | Val R² Accuracy: 98.62%
...
```

After training:

```text id="gwbkfv"
Training Complete
----------------------------
Final Loss     : 0.0032
Final Accuracy : 99.31%
```

---

# Visualization

After training, the model generates a graph comparing:

* True sine wave values
* Model predictions

The visualization allows you to see how closely the neural network approximates the underlying mathematical function.

---

# Learning Objectives

This project was built to gain practical experience with:

* Regression using neural networks
* Function approximation
* Feedforward neural networks
* Dropout regularization
* Backpropagation
* Adam optimization
* Mean Squared Error
* R² evaluation
* Data visualization with Matplotlib

---

# Possible Improvements

Future enhancements include:

* Learning rate scheduling
* Early stopping
* Batch normalization
* Residual neural networks
* Hyperparameter tuning
* Saving and loading trained models
* TensorBoard logging
* Predicting noisy sine waves
* Comparing different activation functions (ReLU, Tanh, GELU)

---

# Project Structure

```text id="gr7jlwm"
Sine-Wave-Regression/
├── Model.py
└── README.md
```

---

# Goal

The goal of this project is to understand how neural networks perform regression by learning a continuous mathematical function. It provides hands-on experience with neural network training, evaluation, and visualization while demonstrating the differences between regression and classification problems in deep learning.
