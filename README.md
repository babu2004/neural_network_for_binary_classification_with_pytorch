# Rice Type Classification

This project demonstrates a binary classification task to classify different types of rice using a simple PyTorch neural network. The dataset contains various features of rice grains.

## Table of Contents
1.  [Problem Statement](#problem-statement)
2.  [Dataset](#dataset)
3.  [Approach](#approach)
    *   [Data Loading and Preprocessing](#data-loading-and-preprocessing)
    *   [Model Architecture](#model-architecture)
    *   [Training](#training)
    *   [Evaluation](#evaluation)
4.  [Results](#results)
5.  [Key Learnings](#key-learnings)
6.  [Future Improvements](#future-improvements)
7.  [Libraries Used](#libraries-used)

## Problem Statement
The objective of this project is to develop a machine learning model capable of accurately classifying different types of rice based on their morphological characteristics. This binary classification task aims to distinguish between two rice varieties using a set of numerical features extracted from rice grains.

## Dataset
The dataset used for this classification task is `riceClassification.csv`. It contains various features such as Area, MajorAxisLength, MinorAxisLength, Eccentricity, ConvexArea, EquivDiameter, Extent, Perimeter, Roundness, and AspectRatio, along with a 'Class' column indicating the rice type (binary classification, 0 or 1).

## Approach

### Data Loading and Preprocessing
1.  **Load Data**: The `riceClassification.csv` file was loaded into a pandas DataFrame.
2.  **Handle Missing Values**: An initial check confirmed no missing values were present in the dataset.
3.  **Feature Cleaning**: The 'id' column was removed as it serves no predictive purpose for classification.
4.  **Normalization**: All numerical features were normalized by dividing them by their absolute maximum value. This scales all features to a range between 0 and 1, which helps in stabilizing and speeding up the training of neural networks.
5.  **Data Splitting**: The dataset was systematically split into training, validation, and test sets using `sklearn.model_selection.train_test_split`:
    *   An initial split allocated 80% for full training and 20% for the test set.
    *   The full training set was then further partitioned into a training set (75% of this subset, or 60% of original data) and a validation set (25% of this subset, or 20% of original data).
6.  **PyTorch Dataset and DataLoader**: Custom `Dataset` and `DataLoader` classes were implemented to efficiently manage and batch the data for PyTorch model training. This included converting NumPy arrays to PyTorch tensors with appropriate data types.

### Model Architecture
A simple feed-forward neural network, named `MyModel`, was constructed using `torch.nn.Module`. It consists of:
*   **Input Layer**: A fully connected linear layer (`nn.Linear`) that maps the 10 input features to 10 hidden neurons.
*   **Output Layer**: Another fully connected linear layer that maps the 10 hidden neurons to a single output neuron.
*   **Activation Function**: A `Sigmoid` activation function (`nn.Sigmoid`) is applied to the output of the final linear layer, suitable for binary classification, producing a probability score between 0 and 1.

### Training
*   **Loss Function**: Binary Cross-Entropy Loss (`nn.BCELoss()`) was chosen as the objective function, which is standard for binary classification tasks.
*   **Optimizer**: The Adam optimizer (`torch.optim.Adam`) was used for weight optimization, with a learning rate of `1e-3`.
*   **Epochs**: The model was trained for 10 epochs.
*   **Batch Size**: A batch size of 8 was utilized for processing data during both training and validation phases.

### Evaluation
During the training process, the model's performance was rigorously monitored. At the end of each epoch, both training and validation loss and accuracy were calculated. Post-training, the final model was evaluated on a completely unseen test set to provide an unbiased estimate of its generalization capabilities.

## Results
The neural network model demonstrated strong performance in classifying rice types:
*   **Training Accuracy (Epoch 10)**: 98.64%
*   **Validation Accuracy (Epoch 10)**: 98.65%
*   **Test Accuracy**: 98.59%

These metrics indicate that the model achieved high accuracy on both seen and unseen data, suggesting good generalization without significant signs of overfitting within the 10 epochs.

## Key Learnings
*   Data normalization is crucial for the stability and performance of neural networks, especially with diverse feature scales.
*   A relatively simple feed-forward neural network can achieve high accuracy on well-structured tabular datasets.
*   Monitoring validation loss and accuracy during training is vital for detecting overfitting early.
*   The choice of `BCELoss` and `Adam` optimizer with appropriate learning rate are effective for binary classification tasks.

## Future Improvements
*   **Hyperparameter Tuning**: Explore different numbers of hidden layers, neurons per layer, learning rates, and optimizers to potentially improve model performance further.
*   **Regularization Techniques**: Implement regularization methods like dropout or L1/L2 regularization to enhance generalization and prevent overfitting.
*   **Cross-Validation**: Utilize k-fold cross-validation for a more robust evaluation of the model's performance across different data splits.
*   **Feature Engineering**: Investigate the creation of new features or combinations of existing ones that might provide more discriminative power.
*   **Advanced Architectures**: Experiment with more complex neural network architectures if the problem complexity increases or if higher accuracy is required.

## Libraries Used
*   `pandas`: For data manipulation and analysis.
*   `numpy`: For numerical operations.
*   `sklearn`: Specifically for `train_test_split`.
*   `torch`: The core PyTorch library for building neural networks.
*   `torch.nn`: Neural network modules.
*   `torch.optim`: Optimization algorithms.
*   `torch.utils.data`: Utilities for data loading.
*   `torchsummary`: For summarizing model architecture.
*   `matplotlib.pyplot`: For plotting and visualization.