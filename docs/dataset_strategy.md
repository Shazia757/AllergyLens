# Training and Evaluation Dataset Strategy

### Training Dataset
The training dataset is used to teach the model by learning its parameters, such as weights and biases.

### Validation Dataset
The validation dataset is used to compare models and tune hyperparameters. It helps identify overfitting and guides model selection.

### Test Dataset
The test dataset is reserved for final, independent evaluation. We should not repeatedly tune the model based on test results, as this can lead to data leakage and an unreliable estimate of generalization performance.

### Stratification
Stratification aims to preserve the proportion of each class across the training, validation, and test splits.

### Current Dataset Status
The current dataset contains four ingredient records, but none has been verified. Therefore, there are currently zero eligible verified records for model training. We must verify the records before using them as ground-truth training data.