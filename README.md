# Quadratic Discriminant Analysis QDA for Digit Classification

## Project Overview

This project presents an implementation of Quadratic Discriminant Analysis, known as QDA, for handwritten digit classification.

QDA is a supervised machine learning algorithm used for classification problems. It is similar to Linear Discriminant Analysis, but it is more flexible because it allows each class to have its own covariance matrix.

The goal of this project is to understand how QDA works and apply it to a digit classification dataset.

## Objectives

The main objectives of this project are:

- Understand the theoretical idea of Quadratic Discriminant Analysis.
- Apply QDA to a classification problem.
- Train and test a QDA model using Python.
- Evaluate the model using accuracy, confusion matrix, and classification report.
- Visualize the results using graphs.

## What is QDA?

Quadratic Discriminant Analysis is a classification method based on Bayes theorem.

QDA assumes that the data of each class follows a Gaussian distribution. Unlike LDA, QDA does not assume that all classes share the same covariance matrix.

Because of this, QDA can create quadratic decision boundaries.

## Difference Between LDA and QDA

| Criteria            | LDA                    | QDA                      |
| ------------------- | ---------------------- | ------------------------ |
| Decision boundary   | Linear                 | Quadratic                |
| Covariance matrix   | Shared between classes | Different for each class |
| Flexibility         | Less flexible          | More flexible            |
| Risk of overfitting | Lower                  | Higher                   |
| Best use case       | Similar class variance | Different class variance |

## Technologies Used

- Python
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Dataset

This project uses the digits dataset from Scikit-learn.

The dataset contains images of handwritten digits from 0 to 9. Each image is represented by numerical pixel values.

## Repository Structure

```txt
QDA_MNIST_Project/
│
├── README.md
├── requirements.txt
├── qda_mnist.py
│
├── images/
│   ├── sample_digits.png
│   ├── confusion_matrix.png
│   └── accuracy_plot.png
│
└── docs/
    └── index.html
```
