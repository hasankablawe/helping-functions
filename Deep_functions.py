"""
Deep_functions.py
================
A comprehensive utility library for deep learning, machine learning, and data science workflows.

Features:
- Data preprocessing, splitting, outlier detection, encoding, augmentation
- Model utilities for PyTorch and scikit-learn (save/load, summary, LoRA, AMP, distributed, ensemble)
- Training and evaluation helpers (loops, early stopping, metrics, learning rate finder, gradient clipping)
- Visualization (confusion matrix, ROC, PR, feature importance, Grad-CAM, image grid, etc.)
- Experiment management (logger, config loader, environment info, reproducibility)
- Debugging and performance (NaN/Inf check, GPU memory cleaner, timer, error handling)
- Discoverability (table of contents, CLI entrypoint, example usage block)

Usage:
- Import as a module or run as a script for CLI and examples.
- See requirements.txt for dependencies.
"""

import os
import sys
import time
import random
import numpy as np
import pandas as pd
from contextlib import contextmanager
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

# Optional/rare dependencies are imported locally in functions with comments.


def walk_through_dir(dir_path: str):
    """
    Walks through dir_path returning its contents.
    Args:
    dir_path (str): target directory

    Returns:
    A print out of:
      number of subdiretories in dir_path
      number of images (files) in each subdirectory
      name of each subdirectory
    """
    import os

    for dirpath, dirnames, filenames in os.walk(dir_path):
        print(
            f"There are {len(dirnames)} directories and {len(filenames)} images in '{dirpath}'.")


def set_seed(seed: int = 42):
    """
    Sets random seed for reproducibility across numpy, random, and torch.
    """
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def download_data(source: str,
                  destination: str,
                  remove_source: bool = True):
    import os
    import zipfile
    from pathlib import Path
    import requests

    """Downloads a zipped dataset from source and unzips to destination.

    Args:
        source (str): A link to a zipped file containing data.
        destination (str): A target directory to unzip data to.
        remove_source (bool): Whether to remove the source after downloading and extracting.
    
    Returns:
        pathlib.Path to downloaded data.
    """
    # Setup path to data folder
    data_path = Path("data/")
    image_path = data_path / destination

    # If the image folder doesn't exist, download it and prepare it...
    if image_path.is_dir():
        print(f"[INFO] {image_path} directory exists, skipping download.")
    else:
        print(f"[INFO] Did not find {image_path} directory, creating one...")
        image_path.mkdir(parents=True, exist_ok=True)

        # Download pizza, steak, sushi data
        target_file = Path(source).name
        with open(data_path / target_file, "wb") as f:
            request = requests.get(source)
            print(f"[INFO] Downloading {target_file} from {source}...")
            f.write(request.content)

        # Check if the file is a zip file
        if target_file.lower().endswith('.zip'):
            # Unzip the data
            try:
                with zipfile.ZipFile(data_path / target_file, "r") as zip_ref:
                    print(f"[INFO] Unzipping {target_file} data...")
                    zip_ref.extractall(image_path)
            except zipfile.BadZipFile:
                print(f"[ERROR] {target_file} is not a valid zip file!")
                return None
        else:
            # If not a zip file, just copy it to the destination
            print(
                f"[INFO] {target_file} is not a zip file, copying to destination...")
            import shutil
            shutil.copy2(data_path / target_file, image_path / target_file)

        # Remove source file if requested
        if remove_source:
            os.remove(data_path / target_file)

    return image_path


def split_dataset(dir_path: str,
                  train_ratio: float = 0.7,
                  val_ratio: float = 0.15,
                  seed: int = 42):
    import os
    import random
    import shutil
    from pathlib import Path

    """
     Splits dataset in dir_path into train, validation, and test sets.
    
     Args:
         dir_path (str): Path to directory containing class subdirectories.
         train_ratio (float): Proportion of data for training (default: 0.7).
         val_ratio (float): Proportion of data for validation (default: 0.15).
         seed (int): Random seed for reproducibility (default: 42).
    
     Returns:
         None: Creates train/, val/, and test/ directories with copied files.
     """
    random.seed(seed)
    data_path = Path(dir_path)
    split_path = data_path.parent / "split_data"

    for split in ["train", "val", "test"]:
        (split_path / split).mkdir(parents=True, exist_ok=True)

    for class_dir in data_path.iterdir():
        if not class_dir.is_dir():
            continue
        files = list(class_dir.glob("*"))
        random.shuffle(files)

        n_train = int(len(files) * train_ratio)
        n_val = int(len(files) * val_ratio)

        for i, file in enumerate(files):
            split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
            dest_dir = split_path / split / class_dir.name
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, dest_dir / file.name)

    print(f"[INFO] Dataset split into train, val, and test in {split_path}")


def show_random_images(data_dir: str, n: int = 5):
    """
    Shows n random images from data_dir.
    """
    import os
    import random
    from PIL import Image
    import matplotlib.pyplot as plt

    all_images = []
    for root, _, files in os.walk(data_dir):
        for file in files:
            if file.lower().endswith(('png', 'jpg', 'jpeg')):
                all_images.append(os.path.join(root, file))
    samples = random.sample(all_images, min(n, len(all_images)))
    plt.figure(figsize=(15, 3))
    for i, img_path in enumerate(samples):
        img = Image.open(img_path)
        plt.subplot(1, n, i+1)
        plt.imshow(img)
        plt.axis('off')
        plt.title(os.path.basename(img_path))
    plt.show()


def plot_training_curves(history: Dict[str, Any], metric: str = 'loss'):
    """
    Plots training and validation curves.
    history: dict with keys 'train_loss', 'val_loss', etc.
    """
    import matplotlib.pyplot as plt
    plt.plot(history[f'train_{metric}'], label=f'Train {metric}')
    plt.plot(history[f'val_{metric}'], label=f'Val {metric}')
    plt.xlabel('Epoch')
    plt.ylabel(metric.capitalize())
    plt.legend()
    plt.show()


def save_checkpoint(model, optimizer, epoch: int, loss: float, path: str):
    """
    Saves model and optimizer state.
    """
    import torch
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, path)


def load_checkpoint(model, optimizer, path: str, device: str = 'cpu'):
    """
    Loads model and optimizer state.
    """
    import torch
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['loss']


def count_parameters(model):
    """
    Counts the number of trainable parameters in a PyTorch model.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def one_hot_encode(labels: Union[List[int], np.ndarray], num_classes: int):
    """
    Converts a list or array of integer labels to one-hot encoded format.
    Args:
        labels (list or np.ndarray): Integer labels.
        num_classes (int): Number of classes.
    Returns:
        np.ndarray: One-hot encoded labels.
    """
    labels = np.array(labels)
    return np.eye(num_classes)[labels]


class EarlyStopping:
    """
    Early stops the training if validation loss doesn't improve after a given patience.
    """

    def __init__(self, patience: int = 5, min_delta: float = 0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss: float):
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop


class AverageMeter:
    """
    Computes and stores the average and current value (useful for tracking metrics during training).
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def print_gpu_utilization():
    """
    Prints current GPU utilization using nvidia-smi (if available).
    """
    import subprocess
    try:
        result = subprocess.check_output([
            'nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
            '--format=csv,nounits,noheader'
        ])
        print("GPU Utilization (%, MB used/total):")
        print(result.decode('utf-8'))
    except Exception as e:
        print(f"[INFO] Could not query GPU utilization: {e}")


def get_device():
    """
    Returns the best available device (cuda if available, else cpu).
    """
    import torch
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def describe_dataframe(df: pd.DataFrame):
    """
    Prints basic info and statistics of a pandas DataFrame.
    """
    print(df.info())
    print(df.describe())
    print(df.head())


def plot_confusion_matrix(y_true: Union[List[int], np.ndarray], y_pred: Union[List[int], np.ndarray], class_names: Optional[List[str]] = None, normalize: bool = False):
    """
    Plots a confusion matrix using matplotlib.
    """
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    import numpy as np
    cm = confusion_matrix(
        y_true, y_pred, normalize='true' if normalize else None)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(
        len(class_names)) if class_names is not None else np.arange(cm.shape[0])
    plt.xticks(tick_marks, class_names,
               rotation=45) if class_names is not None else None
    plt.yticks(tick_marks, class_names) if class_names is not None else None
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], fmt),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.show()


def plot_roc_curve(y_true: Union[List[int], np.ndarray], y_score: Union[List[float], np.ndarray]):
    """
    Plots ROC curve for binary classification.
    """
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()


def plot_precision_recall_curve(y_true: Union[List[int], np.ndarray], y_score: Union[List[float], np.ndarray]):
    """
    Plots Precision-Recall curve for binary classification.
    """
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, average_precision_score
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    avg_precision = average_precision_score(y_true, y_score)
    plt.figure()
    plt.step(recall, precision, where='post')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall curve: AP={avg_precision:.2f}')
    plt.show()


def plot_feature_importance(importances: Union[List[float], np.ndarray], feature_names: List[str], top_n: int = 10):
    """
    Plots top_n feature importances as a bar chart.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    indices = np.argsort(importances)[-top_n:][::-1]
    plt.figure(figsize=(8, 5))
    plt.title('Feature Importances')
    plt.bar(range(top_n), importances[indices], align='center')
    plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=45)
    plt.tight_layout()
    plt.show()


def plot_correlation_matrix(df: pd.DataFrame):
    """
    Plots a correlation matrix heatmap for a pandas DataFrame.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    corr = df.corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm')
    plt.title('Correlation Matrix')
    plt.show()


def plot_class_distribution(y: Union[List[int], np.ndarray], class_names: Optional[List[str]] = None):
    """
    Plots the distribution of classes in a target array.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    unique, counts = np.unique(y, return_counts=True)
    plt.bar(unique if class_names is None else [
            class_names[i] for i in unique], counts)
    plt.xlabel('Class')
    plt.ylabel('Count')
    plt.title('Class Distribution')
    plt.show()


def plot_learning_rate_schedule(lr_scheduler, epochs: int):
    """
    Plots the learning rate schedule over epochs.
    """
    import matplotlib.pyplot as plt
    lrs = [lr_scheduler.get_lr()[0] for _ in range(epochs)]
    plt.plot(range(epochs), lrs)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.show()


def plot_image_grid(images: List[Any], nrow: int = 4, ncol: int = 4, titles: Optional[List[str]] = None):
    """
    Plots a grid of images.
    """
    import matplotlib.pyplot as plt
    plt.figure(figsize=(ncol * 3, nrow * 3))
    for i in range(nrow * ncol):
        if i >= len(images):
            break
        plt.subplot(nrow, ncol, i + 1)
        plt.imshow(images[i])
        plt.axis('off')
        if titles is not None:
            plt.title(titles[i])
    plt.tight_layout()
    plt.show()


def plot_histogram(data: Union[List[float], np.ndarray], bins: int = 30, title: str = 'Histogram', xlabel: str = 'Value', ylabel: str = 'Frequency'):
    """
    Plots a histogram of the data.
    """
    import matplotlib.pyplot as plt
    plt.hist(data, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.show()


def plot_boxplot(data: Union[List[float], np.ndarray], labels: Optional[List[str]] = None, title: str = 'Boxplot'):
    """
    Plots a boxplot for the given data.
    """
    import matplotlib.pyplot as plt
    plt.boxplot(data, labels=labels)
    plt.title(title)
    plt.show()


def plot_scatter(x: Union[List[float], np.ndarray], y: Union[List[float], np.ndarray], title: str = 'Scatter Plot', xlabel: str = 'X', ylabel: str = 'Y'):
    """
    Plots a scatter plot of x vs y.
    """
    import matplotlib.pyplot as plt
    plt.scatter(x, y)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.show()


def plot_pairplot(df: pd.DataFrame, hue: Optional[str] = None):
    """
    Plots a pairplot for a pandas DataFrame using seaborn.
    """
    import seaborn as sns
    sns.pairplot(df, hue=hue)


def train_test_split_df(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Splits a pandas DataFrame into train and test sets.
    """
    from sklearn.model_selection import train_test_split
    return train_test_split(df, test_size=test_size, random_state=random_state)


def standardize_data(X_train: Union[np.ndarray, pd.DataFrame], X_test: Union[np.ndarray, pd.DataFrame]):
    """
    Standardizes features by removing the mean and scaling to unit variance.
    """
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled


def compute_classification_metrics(y_true: Union[List[int], np.ndarray], y_pred: Union[List[int], np.ndarray]):
    """
    Computes accuracy, precision, recall, and F1 score for classification.
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted'),
        'recall': recall_score(y_true, y_pred, average='weighted'),
        'f1': f1_score(y_true, y_pred, average='weighted')
    }
    return metrics


def impute_missing_values(df: pd.DataFrame, strategy: str = 'mean'):
    """
    Imputes missing values in a pandas DataFrame using the specified strategy.
    """
    from sklearn.impute import SimpleImputer
    import pandas as pd
    imputer = SimpleImputer(strategy=strategy)
    df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
    return df_imputed


def label_encode(labels: Union[List[str], np.ndarray]):
    """
    Encodes categorical labels as integers.
    """
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    return le.fit_transform(labels), le


def label_decode(encoded_labels: Union[List[int], np.ndarray], label_encoder):
    """
    Decodes integer labels back to original categories.
    """
    return label_encoder.inverse_transform(encoded_labels)


def augment_image(image, rotation=15, flip=True, noise_std=0.01):
    """
    Applies simple augmentations: rotation, horizontal flip, and Gaussian noise.
    """
    import numpy as np
    from PIL import Image, ImageOps
    import random
    # Rotation
    angle = random.uniform(-rotation, rotation)
    image = image.rotate(angle)
    # Flip
    if flip and random.random() > 0.5:
        image = ImageOps.mirror(image)
    # Gaussian noise
    arr = np.array(image).astype(np.float32)
    arr += np.random.normal(0, noise_std * 255, arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


class CustomDatasetTemplate:
    """
    Template for a custom PyTorch Dataset.
    """

    def __init__(self, data: Union[List[Any], np.ndarray], targets: Union[List[int], np.ndarray], transform: Optional[Callable] = None):
        import torch
        self.data = data
        self.targets = targets
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        x = self.data[idx]
        y = self.targets[idx]
        if self.transform:
            x = self.transform(x)
        return x, y


def simple_training_loop(model, dataloader, optimizer, criterion, device, epochs: int = 1):
    """
    Simple PyTorch training loop template.
    """
    import torch
    model.to(device)
    for epoch in range(epochs):
        model.train()
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")


def find_learning_rate(model, dataloader, optimizer, criterion, device, init_value: float = 1e-8, final_value: float = 10., beta: float = 0.98):
    """
    Learning rate finder for PyTorch models.
    """
    import torch
    import numpy as np
    num = len(dataloader) - 1
    mult = (final_value / init_value) ** (1/num)
    lr = init_value
    optimizer.param_groups[0]['lr'] = lr
    avg_loss = 0.
    best_loss = 0.
    batch_num = 0
    losses = []
    log_lrs = []
    for x, y in dataloader:
        batch_num += 1
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        avg_loss = beta * avg_loss + (1-beta) * loss.item()
        smoothed_loss = avg_loss / (1 - beta**batch_num)
        if batch_num > 1 and smoothed_loss > 4 * best_loss:
            break
        if smoothed_loss < best_loss or batch_num == 1:
            best_loss = smoothed_loss
        losses.append(smoothed_loss)
        log_lrs.append(np.log10(lr))
        loss.backward()
        optimizer.step()
        lr *= mult
        optimizer.param_groups[0]['lr'] = lr
    return log_lrs, losses


def clip_gradients(model, max_norm: float = 1.0):
    """
    Clips gradients to prevent exploding gradients.
    """
    import torch
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)


def load_config(path: str):
    """
    Loads a YAML or JSON config file.
    """
    import os
    if path.endswith('.yaml') or path.endswith('.yml'):
        import yaml
        with open(path, 'r') as f:
            return yaml.safe_load(f)
    elif path.endswith('.json'):
        import json
        with open(path, 'r') as f:
            return json.load(f)
    else:
        raise ValueError("Unsupported config file format.")


class SimpleLogger:
    """
    Simple logger for saving metrics and messages to a file.
    """

    def __init__(self, log_path: str):
        self.log_path = log_path

    def log(self, message: str):
        with open(self.log_path, 'a') as f:
            f.write(message + '\n')
        print(message)


def wandb_init(project: str, config: Optional[Dict[str, Any]] = None):
    """
    Initializes Weights & Biases logging.
    """
    import wandb
    wandb.init(project=project, config=config)


def tensorboard_writer(log_dir: str):
    """
    Returns a TensorBoard SummaryWriter.
    """
    from torch.utils.tensorboard import SummaryWriter
    return SummaryWriter(log_dir)


def visualize_activation_map(model, image, target_layer):
    """
    Visualizes activation maps for a given layer in a CNN.
    """
    import torch
    import matplotlib.pyplot as plt
    activations = []

    def hook_fn(module, input, output):
        activations.append(output.detach().cpu())
    handle = getattr(model, target_layer).register_forward_hook(hook_fn)
    _ = model(image.unsqueeze(0))
    handle.remove()
    act = activations[0][0]
    num_maps = min(8, act.shape[0])
    plt.figure(figsize=(15, 5))
    for i in range(num_maps):
        plt.subplot(1, num_maps, i+1)
        plt.imshow(act[i], cmap='viridis')
        plt.axis('off')
    plt.show()


def gradio_demo_template(predict_fn, input_type: str = 'text', output_type: str = 'text'):
    """
    Creates a simple Gradio demo for a prediction function.
    """
    import gradio as gr
    iface = gr.Interface(fn=predict_fn, inputs=input_type, outputs=output_type)
    iface.launch()


def check_tensor_validity(tensor: torch.Tensor):
    """
    Checks if a tensor contains NaN or Inf values.
    """
    import torch
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        print("[WARNING] Tensor contains NaN or Inf values!")
        return False
    return True


@contextmanager
def timer(name: str = "Block"):
    start = time.time()
    yield
    print(f"[{name}] done in {time.time() - start:.2f} s")


def clean_gpu_memory():
    """
    Frees up unused GPU memory.
    """
    import torch
    torch.cuda.empty_cache()


def setup_distributed_training():
    """
    Sets up distributed training for multi-GPU.
    """
    import torch
    import torch.distributed as dist
    import os
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    return local_rank


def amp_training_step(model, optimizer, criterion, x, y, scaler):
    """
    Performs a single mixed precision training step.
    """
    import torch
    optimizer.zero_grad()
    with torch.cuda.amp.autocast():
        output = model(x)
        loss = criterion(output, y)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return loss.item()


def lora_finetune(model, lora_rank: int = 4):
    """
    Example LoRA (Low-Rank Adaptation) setup for a PyTorch nn.Linear layer.
    """
    import torch
    import torch.nn as nn
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            in_features, out_features = module.in_features, module.out_features
            lora_A = nn.Parameter(torch.randn(lora_rank, in_features) * 0.01)
            lora_B = nn.Parameter(torch.randn(out_features, lora_rank) * 0.01)
            module.register_parameter('lora_A', lora_A)
            module.register_parameter('lora_B', lora_B)
    print("[INFO] LoRA parameters added to Linear layers.")


def print_function_doc_and_example(func):
    """
    Prints the docstring and an example usage for a function.
    """
    print(func.__doc__)
    if hasattr(func, '__example__'):
        print("Example:")
        print(func.__example__)


def error_handling_decorator(func):
    """
    Decorator to catch and log errors in a function.
    """
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            print(f"[ERROR] {func.__name__}: {e}")
            return None
    return wrapper


def table_of_contents():
    """
    Prints all functions and classes in this script with their docstrings (first line only).
    """
    import inspect
    import sys
    current_module = sys.modules[__name__]
    for name, obj in inspect.getmembers(current_module):
        if inspect.isfunction(obj) or inspect.isclass(obj):
            doc = inspect.getdoc(obj)
            if doc:
                doc = doc.split('\n')[0]
            print(f"{name}: {doc}")


def model_summary(model, input_size: Tuple[int, int, int], device: str = 'cpu'):
    """
    Prints a summary of a PyTorch model (like Keras model.summary()).
    """
    import torch
    from torchsummary import summary
    model.to(device)
    summary(model, input_size)


def regression_metrics(y_true: Union[List[float], np.ndarray], y_pred: Union[List[float], np.ndarray]):
    """
    Computes RMSE, MAE, and R2 for regression tasks.
    """
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    import numpy as np
    return {
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
        'mae': mean_absolute_error(y_true, y_pred),
        'r2': r2_score(y_true, y_pred)
    }


def train_val_test_split_df(df: pd.DataFrame, target_col: str, val_size: float = 0.15, test_size: float = 0.15, random_state: int = 42, stratify: bool = True):
    """
    Splits a DataFrame into train, val, and test sets (optionally stratified).
    """
    from sklearn.model_selection import train_test_split
    stratify_col = df[target_col] if stratify else None
    train_df, temp_df = train_test_split(
        df, test_size=val_size+test_size, random_state=random_state, stratify=stratify_col)
    stratify_temp = temp_df[target_col] if stratify else None
    val_df, test_df = train_test_split(temp_df, test_size=test_size/(
        val_size+test_size), random_state=random_state, stratify=stratify_temp)
    return train_df, val_df, test_df


def print_environment_info():
    """
    Prints Python, CUDA, PyTorch, and key package versions for reproducibility.
    """
    import sys
    import torch
    import numpy
    import sklearn
    import matplotlib
    print(f"Python: {sys.version}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"NumPy: {numpy.__version__}")
    print(f"scikit-learn: {sklearn.__version__}")
    print(f"matplotlib: {matplotlib.__version__}")


def plot_lr_finder(log_lrs: Union[List[float], np.ndarray], losses: Union[List[float], np.ndarray]):
    """
    Plots the learning rate finder results.
    """
    import matplotlib.pyplot as plt
    plt.plot(log_lrs, losses)
    plt.xlabel('Log10 Learning Rate')
    plt.ylabel('Loss')
    plt.title('Learning Rate Finder')
    plt.show()


def grad_cam_visualizer(model, image_tensor: torch.Tensor, target_class: int, target_layer: str):
    """
    Visualizes Grad-CAM for a CNN model.
    Args:
        model: PyTorch model
        image_tensor: input image tensor (1, C, H, W)
        target_class: int, class index
        target_layer: str, name of the layer
    """
    import torch
    import torch.nn.functional as F
    import matplotlib.pyplot as plt
    activations = []
    gradients = []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])
    layer = dict([*model.named_modules()])[target_layer]
    handle_f = layer.register_forward_hook(forward_hook)
    handle_b = layer.register_backward_hook(backward_hook)
    model.eval()
    output = model(image_tensor)
    model.zero_grad()
    class_loss = output[0, target_class]
    class_loss.backward()
    act = activations[0].detach().cpu()[0]
    grad = gradients[0].detach().cpu()[0]
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = (weights * act).sum(0)
    cam = F.relu(cam)
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    plt.imshow(image_tensor.cpu().squeeze().permute(1, 2, 0))
    plt.imshow(cam, cmap='jet', alpha=0.5)
    plt.title('Grad-CAM')
    plt.axis('off')
    plt.show()
    handle_f.remove()
    handle_b.remove()


def detect_outliers_zscore(df: pd.DataFrame, threshold: float = 3.0):
    """
    Detects outliers in a DataFrame using Z-score method.
    Returns a boolean DataFrame where True indicates an outlier.
    """
    import numpy as np
    z_scores = (df - df.mean()) / df.std()
    return np.abs(z_scores) > threshold


def remove_outliers_zscore(df: pd.DataFrame, threshold: float = 3.0):
    """
    Removes rows with outliers from a DataFrame using Z-score method.
    """
    mask = ~detect_outliers_zscore(df, threshold).any(axis=1)
    return df[mask]


def save_sklearn_model(model, path: str):
    """
    Saves a scikit-learn model to disk using joblib.
    """
    import joblib
    joblib.dump(model, path)


def load_sklearn_model(path: str):
    """
    Loads a scikit-learn model from disk using joblib.
    """
    import joblib
    return joblib.load(path)


def ensemble_predict(models: List[Any], X, method: str = 'mean'):
    """
    Makes ensemble predictions from a list of models.
    method: 'mean' for regression, 'vote' for classification.
    """
    import numpy as np
    preds = np.array([m.predict(X) for m in models])
    if method == 'mean':
        return preds.mean(axis=0)
    elif method == 'vote':
        from scipy.stats import mode
        return mode(preds, axis=0).mode[0]
    else:
        raise ValueError("method must be 'mean' or 'vote'")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Deep_functions Utility Library")
    parser.add_argument('--list', action='store_true',
                        help='Print table of contents')
    args = parser.parse_args()
    if args.list:
        print("\nAvailable Functions and Classes:")
        table_of_contents()
    else:
        print("\n[Example Usage]")
        print("- Set seed:")
        set_seed(42)
        print("- Print environment info:")
        print_environment_info()
        print("- Example DataFrame split:")
        import pandas as pd
        df = pd.DataFrame({'A': range(10), 'B': [0, 1]*5, 'target': [0, 1]*5})
        train, val, test = train_val_test_split_df(df, target_col='target')
        print(
            f"Train shape: {train.shape}, Val shape: {val.shape}, Test shape: {test.shape}")
        print("- Detect outliers:")
        print(detect_outliers_zscore(df[['A']], threshold=2.0))
        print("- Remove outliers:")
        print(remove_outliers_zscore(df[['A']], threshold=2.0))
        print("- Regression metrics:")
        y_true = [1, 2, 3, 4]
        y_pred = [1.1, 1.9, 3.2, 3.8]
        print(regression_metrics(y_true, y_pred))
        print("- Table of contents:")
        table_of_contents()
