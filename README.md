# Deep_functions.py

A comprehensive utility library for deep learning, machine learning, and data science workflows. This script is designed to help both beginners and advanced users streamline their projects with ready-to-use, well-documented functions for data processing, model training, evaluation, visualization, and more.

## Features
- Data preprocessing, splitting, outlier detection, encoding, augmentation
- Model utilities for PyTorch and scikit-learn (save/load, summary, LoRA, AMP, distributed, ensemble)
- Training and evaluation helpers (loops, early stopping, metrics, learning rate finder, gradient clipping)
- Visualization (confusion matrix, ROC, PR, feature importance, Grad-CAM, image grid, etc.)
- Experiment management (logger, config loader, environment info, reproducibility)
- Debugging and performance (NaN/Inf check, GPU memory cleaner, timer, error handling)
- Discoverability (table of contents, CLI entrypoint, example usage block)

## Installation
Install all dependencies with:

```bash
pip install -r requirements.txt
```

## Usage
You can import functions from `Deep_functions.py` in your own scripts, or run it directly for CLI and example usage:

```bash
python Deep_functions.py --list  # Lists all available functions and classes
```

---

## Function Reference (with Descriptions & Examples)

### Data Utilities
- `walk_through_dir`: Walks through a directory and prints its structure.
- `split_dataset`: Splits a directory dataset into train, validation, and test sets.
- `train_val_test_split_df`: Splits a DataFrame into train, val, and test sets (optionally stratified).
- `impute_missing_values`: Imputes missing values in a pandas DataFrame using the specified strategy.
- `detect_outliers_zscore`: Detects outliers in a DataFrame using Z-score method.
- `remove_outliers_zscore`: Removes rows with outliers from a DataFrame using Z-score method.
- `label_encode`: Encodes categorical labels as integers.
- `label_decode`: Decodes integer labels back to original categories.
- `one_hot_encode`: Converts a list or array of integer labels to one-hot encoded format.
- `augment_image`: Applies simple augmentations: rotation, horizontal flip, and Gaussian noise.
- `describe_dataframe`: Prints basic info and statistics of a pandas DataFrame.
- `standardize_data`: Standardizes features by removing the mean and scaling to unit variance.

**Example:**
```python
from Deep_functions import impute_missing_values
import pandas as pd
df = pd.DataFrame({'A': [1, None, 3]})
df_filled = impute_missing_values(df, strategy='mean')
```

### Model Utilities
- `count_parameters`: Counts the number of trainable parameters in a PyTorch model.
- `model_summary`: Prints a summary of a PyTorch model (like Keras model.summary()).
- `save_checkpoint` / `load_checkpoint`: Save/load PyTorch model and optimizer state.
- `save_sklearn_model` / `load_sklearn_model`: Save/load scikit-learn models using joblib.
- `get_device`: Returns the best available device (cuda if available, else cpu).
- `lora_finetune`: Example LoRA (Low-Rank Adaptation) setup for a PyTorch nn.Linear layer.
- `setup_distributed_training`: Sets up distributed training for multi-GPU.
- `amp_training_step`: Performs a single mixed precision training step.
- `ensemble_predict`: Makes ensemble predictions from a list of models.
- `CustomDatasetTemplate`: Template for a custom PyTorch Dataset.

**Example:**
```python
from Deep_functions import count_parameters
import torch.nn as nn
model = nn.Linear(10, 2)
print(count_parameters(model))
```

### Training & Evaluation
- `set_seed`: Sets random seed for reproducibility across numpy, random, and torch.
- `simple_training_loop`: Simple PyTorch training loop template.
- `EarlyStopping`: Early stops the training if validation loss doesn't improve after a given patience.
- `AverageMeter`: Computes and stores the average and current value (useful for tracking metrics during training).
- `clip_gradients`: Clips gradients to prevent exploding gradients.
- `find_learning_rate`: Learning rate finder for PyTorch models.
- `regression_metrics`: Computes RMSE, MAE, and R2 for regression tasks.
- `compute_classification_metrics`: Computes accuracy, precision, recall, and F1 score for classification.
- `plot_training_curves`: Plots training and validation curves.
- `plot_lr_finder`: Plots the learning rate finder results.
- `plot_learning_rate_schedule`: Plots the learning rate schedule over epochs.

**Example:**
```python
from Deep_functions import regression_metrics
y_true = [1, 2, 3, 4]
y_pred = [1.1, 1.9, 3.2, 3.8]
print(regression_metrics(y_true, y_pred))
```

### Visualization
- `show_random_images`: Shows n random images from a directory.
- `plot_confusion_matrix`: Plots a confusion matrix using matplotlib.
- `plot_roc_curve`: Plots ROC curve for binary classification.
- `plot_precision_recall_curve`: Plots Precision-Recall curve for binary classification.
- `plot_feature_importance`: Plots top_n feature importances as a bar chart.
- `plot_correlation_matrix`: Plots a correlation matrix heatmap for a pandas DataFrame.
- `plot_class_distribution`: Plots the distribution of classes in a target array.
- `plot_image_grid`: Plots a grid of images.
- `plot_histogram`: Plots a histogram of the data.
- `plot_boxplot`: Plots a boxplot for the given data.
- `plot_scatter`: Plots a scatter plot of x vs y.
- `plot_pairplot`: Plots a pairplot for a pandas DataFrame using seaborn.
- `visualize_activation_map`: Visualizes activation maps for a given layer in a CNN.
- `grad_cam_visualizer`: Visualizes Grad-CAM for a CNN model.

**Example:**
```python
from Deep_functions import plot_confusion_matrix
plot_confusion_matrix([0,1,1,0], [0,1,0,0], class_names=['cat','dog'])
```

### Experiment Management & Debugging
- `SimpleLogger`: Simple logger for saving metrics and messages to a file.
- `load_config`: Loads a YAML or JSON config file.
- `wandb_init`: Initializes Weights & Biases logging.
- `tensorboard_writer`: Returns a TensorBoard SummaryWriter.
- `print_environment_info`: Prints Python, CUDA, PyTorch, and key package versions for reproducibility.
- `print_gpu_utilization`: Prints current GPU utilization using nvidia-smi (if available).
- `clean_gpu_memory`: Frees up unused GPU memory.
- `check_tensor_validity`: Checks if a tensor contains NaN or Inf values.
- `timer`: Context manager for timing code blocks.
- `error_handling_decorator`: Decorator to catch and log errors in a function.
- `print_function_doc_and_example`: Prints the docstring and an example usage for a function.
- `table_of_contents`: Prints all functions and classes in this script with their docstrings (first line only).

**Example:**
```python
from Deep_functions import print_environment_info, timer
print_environment_info()
with timer("My Block"):
    # your code here
    pass
```

---

## License
MIT License
