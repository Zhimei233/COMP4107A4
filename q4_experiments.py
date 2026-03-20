# q4_experiments.py
import copy
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from PIL import Image, UnidentifiedImageError
import matplotlib.pyplot as plt

from assignment4 import Linnaeus5Dataset


# Only used for Q4(a), where we need to change preprocessing
class Linnaeus5DatasetWithTransform(torch.utils.data.Dataset):
  def __init__(self, dataset_directory, transform):
    self.image_paths = []
    self.transform = transform

    valid_extensions = (".jpg", ".jpeg", ".png")

    for root, _, files in os.walk(dataset_directory):
      for file_name in files:
        if file_name.lower().endswith(valid_extensions):
          full_path = os.path.join(root, file_name)
          try:
            with Image.open(full_path) as img:
              img.verify()
            self.image_paths.append(full_path)
          except (UnidentifiedImageError, OSError, IOError):
            continue

  def __len__(self):
    return len(self.image_paths)

  def __getitem__(self, index):
    image_path = self.image_paths[index]

    try:
      image = Image.open(image_path).convert("RGB")
      x = self.transform(image)
    except (UnidentifiedImageError, OSError, IOError):
      x = torch.zeros((3, 32, 32), dtype=torch.float32)

    y = x
    return x, y


# Same basic architecture as Q2, but extended for Q4 experiments
class Q4Autoencoder(nn.Module):
  def __init__(self, use_batchnorm=False, dropout_rate=0.0, output_activation="sigmoid"):
    super().__init__()

    encoder_layers = [
      nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)
    ]
    if use_batchnorm:
      encoder_layers.append(nn.BatchNorm2d(16))
    encoder_layers.append(nn.ReLU())
    if dropout_rate > 0:
      encoder_layers.append(nn.Dropout2d(dropout_rate))

    encoder_layers.append(
      nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
    )
    if use_batchnorm:
      encoder_layers.append(nn.BatchNorm2d(32))
    encoder_layers.append(nn.ReLU())
    if dropout_rate > 0:
      encoder_layers.append(nn.Dropout2d(dropout_rate))

    encoder_layers.append(
      nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
    )
    if use_batchnorm:
      encoder_layers.append(nn.BatchNorm2d(64))
    encoder_layers.append(nn.ReLU())
    if dropout_rate > 0:
      encoder_layers.append(nn.Dropout2d(dropout_rate))

    decoder_layers = [
      nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1)
    ]
    if use_batchnorm:
      decoder_layers.append(nn.BatchNorm2d(32))
    decoder_layers.append(nn.ReLU())
    if dropout_rate > 0:
      decoder_layers.append(nn.Dropout2d(dropout_rate))

    decoder_layers.append(
      nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1)
    )
    if use_batchnorm:
      decoder_layers.append(nn.BatchNorm2d(16))
    decoder_layers.append(nn.ReLU())
    if dropout_rate > 0:
      decoder_layers.append(nn.Dropout2d(dropout_rate))

    decoder_layers.append(
      nn.ConvTranspose2d(16, 3, kernel_size=3, stride=2, padding=1, output_padding=1)
    )

    if output_activation == "sigmoid":
      decoder_layers.append(nn.Sigmoid())
    elif output_activation == "tanh":
      decoder_layers.append(nn.Tanh())
    else:
      raise ValueError("output_activation must be 'sigmoid' or 'tanh'")

    self.encoder = nn.Sequential(*encoder_layers)
    self.decoder = nn.Sequential(*decoder_layers)

  def forward(self, x):
    x = self.encoder(x)
    x = self.decoder(x)
    return x


def create_train_validation_loaders(dataset, batch_size=64):
  torch.manual_seed(0)

  validation_size = max(1, int(0.2 * len(dataset)))
  training_size = len(dataset) - validation_size

  if training_size == 0:
    training_size = len(dataset) - 1
    validation_size = 1

  training_dataset, validation_dataset = random_split(
    dataset, [training_size, validation_size]
  )

  training_loader = DataLoader(training_dataset, batch_size=batch_size, shuffle=True)
  validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)

  return training_loader, validation_loader, training_dataset, validation_dataset


def create_test_loader(dataset, batch_size=64):
  test_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
  return test_loader


def evaluate_model(model, data_loader, criterion, device):
  model.eval()
  total_loss = 0.0

  with torch.no_grad():
    for x, y in data_loader:
      x = x.to(device)
      y = y.to(device)

      outputs = model(x)
      loss = criterion(outputs, y)
      total_loss += loss.item() * x.size(0)

  return total_loss / len(data_loader.dataset)


def train_autoencoder_q4(
  dataset,
  use_batchnorm=False,
  regularization_type="none",
  regularization_value=0.0,
  dropout_rate=0.0,
  learning_rate=0.001,
  num_epochs=10,
  batch_size=64,
  output_activation="sigmoid"
):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

  training_loader, validation_loader, training_dataset, validation_dataset = create_train_validation_loaders(
    dataset,
    batch_size=batch_size
  )

  model = Q4Autoencoder(
    use_batchnorm=use_batchnorm,
    dropout_rate=dropout_rate,
    output_activation=output_activation
  ).to(device)

  criterion = nn.MSELoss()

  weight_decay = 0.0
  if regularization_type == "l2":
    weight_decay = regularization_value

  optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate,
    weight_decay=weight_decay
  )

  for epoch in range(num_epochs):
    model.train()

    for x, y in training_loader:
      x = x.to(device)
      y = y.to(device)

      optimizer.zero_grad()
      outputs = model(x)
      loss = criterion(outputs, y)

      if regularization_type == "l1":
        l1_penalty = 0.0
        for param in model.parameters():
          l1_penalty += torch.sum(torch.abs(param))
        loss = loss + regularization_value * l1_penalty

      loss.backward()
      optimizer.step()

  training_performance = evaluate_model(model, training_loader, criterion, device)
  validation_performance = evaluate_model(model, validation_loader, criterion, device)

  return model, training_performance, validation_performance


def plot_results(x_values, train_losses, val_losses, x_label, title, filename, x_tick_labels=None):
  plt.figure(figsize=(8, 5))
  plt.plot(x_values, train_losses, marker="o", label="Training Loss")
  plt.plot(x_values, val_losses, marker="o", label="Validation Loss")
  if x_tick_labels is not None:
    plt.xticks(x_values, x_tick_labels)
  plt.xlabel(x_label)
  plt.ylabel("Reconstruction Loss (MSE)")
  plt.title(title)
  plt.legend()
  plt.grid(True)
  plt.tight_layout()
  plt.savefig(filename)
  plt.close()


def experiment_preprocessing(training_data_directory):
  preprocessing_options = {
    "basic": transforms.Compose([
      transforms.Resize((32, 32)),
      transforms.ToTensor()
    ]),
    "imagenet_norm": transforms.Compose([
      transforms.Resize((32, 32)),
      transforms.ToTensor(),
      transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
      )
    ]),
    "minmax_norm": transforms.Compose([
      transforms.Resize((32, 32)),
      transforms.ToTensor(),
      transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
      )
    ])
  }

  train_losses = []
  val_losses = []

  best_model = None
  best_params = None
  best_val_loss = float("inf")

  option_names = list(preprocessing_options.keys())

  for preprocessing_name, transform in preprocessing_options.items():
    dataset = Linnaeus5DatasetWithTransform(training_data_directory, transform)

    output_activation = "tanh" if preprocessing_name == "minmax_norm" else "sigmoid"

    model, train_loss, val_loss = train_autoencoder_q4(
      dataset,
      num_epochs=10,
      output_activation=output_activation
    )

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print("Preprocessing =", preprocessing_name,
          "| train loss =", train_loss,
          "| val loss =", val_loss)

    if val_loss < best_val_loss:
      best_val_loss = val_loss
      best_model = copy.deepcopy(model)
      best_params = {
        "preprocessing_type": preprocessing_name,
        "use_batchnorm": False,
        "regularization_type": "none",
        "regularization_value": 0.0,
        "dropout_rate": 0.0,
        "learning_rate": 0.001,
        "num_epochs": 10,
        "output_activation": output_activation
      }

  plot_results(
    [0, 1, 2],
    train_losses,
    val_losses,
    "Preprocessing Type",
    "Q4(a): Performance vs Preprocessing",
    "q4a_preprocessing.png",
    x_tick_labels=option_names
  )

  return best_model, best_params, best_val_loss, train_losses, val_losses


def experiment_batchnorm(training_data_directory):
  dataset = Linnaeus5Dataset(training_data_directory)

  batchnorm_options = [False, True]
  train_losses = []
  val_losses = []

  best_model = None
  best_params = None
  best_val_loss = float("inf")

  for use_batchnorm in batchnorm_options:
    model, train_loss, val_loss = train_autoencoder_q4(
      dataset,
      use_batchnorm=use_batchnorm,
      num_epochs=10
    )

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print("BatchNorm =", use_batchnorm,
          "| train loss =", train_loss,
          "| val loss =", val_loss)

    if val_loss < best_val_loss:
      best_val_loss = val_loss
      best_model = copy.deepcopy(model)
      best_params = {
        "preprocessing_type": "basic",
        "use_batchnorm": use_batchnorm,
        "regularization_type": "none",
        "regularization_value": 0.0,
        "dropout_rate": 0.0,
        "learning_rate": 0.001,
        "num_epochs": 10,
        "output_activation": "sigmoid"
      }

  plot_results(
    [0, 1],
    train_losses,
    val_losses,
    "Use Batch Normalization",
    "Q4(b): Performance vs Batch Normalization",
    "q4b_batchnorm.png",
    x_tick_labels=["False", "True"]
  )

  return best_model, best_params, best_val_loss, train_losses, val_losses


def experiment_regularization(training_data_directory):
  dataset = Linnaeus5Dataset(training_data_directory)

  regularization_options = [
    ("none", 0.0),
    ("l1", 1e-6),
    ("l2", 1e-5),
    ("l2", 1e-4)
  ]

  train_losses = []
  val_losses = []

  best_model = None
  best_params = None
  best_val_loss = float("inf")

  for regularization_type, regularization_value in regularization_options:
    model, train_loss, val_loss = train_autoencoder_q4(
      dataset,
      regularization_type=regularization_type,
      regularization_value=regularization_value,
      num_epochs=10
    )

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print("Regularization =", regularization_type, regularization_value,
          "| train loss =", train_loss,
          "| val loss =", val_loss)

    if val_loss < best_val_loss:
      best_val_loss = val_loss
      best_model = copy.deepcopy(model)
      best_params = {
        "preprocessing_type": "basic",
        "use_batchnorm": False,
        "regularization_type": regularization_type,
        "regularization_value": regularization_value,
        "dropout_rate": 0.0,
        "learning_rate": 0.001,
        "num_epochs": 10,
        "output_activation": "sigmoid"
      }

  plot_results(
    [0, 1, 2, 3],
    train_losses,
    val_losses,
    "Regularization",
    "Q4(c): Performance vs Regularization",
    "q4c_regularization.png",
    x_tick_labels=["none", "l1_1e-6", "l2_1e-5", "l2_1e-4"]
  )

  return best_model, best_params, best_val_loss, train_losses, val_losses


def experiment_dropout(training_data_directory):
  dataset = Linnaeus5Dataset(training_data_directory)

  dropout_options = [0.0, 0.1, 0.2, 0.3]
  train_losses = []
  val_losses = []

  best_model = None
  best_params = None
  best_val_loss = float("inf")

  for dropout_rate in dropout_options:
    model, train_loss, val_loss = train_autoencoder_q4(
      dataset,
      dropout_rate=dropout_rate,
      num_epochs=10
    )

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print("Dropout =", dropout_rate,
          "| train loss =", train_loss,
          "| val loss =", val_loss)

    if val_loss < best_val_loss:
      best_val_loss = val_loss
      best_model = copy.deepcopy(model)
      best_params = {
        "preprocessing_type": "basic",
        "use_batchnorm": False,
        "regularization_type": "none",
        "regularization_value": 0.0,
        "dropout_rate": dropout_rate,
        "learning_rate": 0.001,
        "num_epochs": 10,
        "output_activation": "sigmoid"
      }

  plot_results(
    dropout_options,
    train_losses,
    val_losses,
    "Dropout Rate",
    "Q4(d): Performance vs Dropout",
    "q4d_dropout.png"
  )

  return best_model, best_params, best_val_loss, train_losses, val_losses


def experiment_learning_rate(training_data_directory):
  dataset = Linnaeus5Dataset(training_data_directory)

  learning_rate_options = [0.0001, 0.0005, 0.001, 0.005]
  train_losses = []
  val_losses = []

  best_model = None
  best_params = None
  best_val_loss = float("inf")

  for learning_rate in learning_rate_options:
    model, train_loss, val_loss = train_autoencoder_q4(
      dataset,
      learning_rate=learning_rate,
      num_epochs=10
    )

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print("Learning rate =", learning_rate,
          "| train loss =", train_loss,
          "| val loss =", val_loss)

    if val_loss < best_val_loss:
      best_val_loss = val_loss
      best_model = copy.deepcopy(model)
      best_params = {
        "preprocessing_type": "basic",
        "use_batchnorm": False,
        "regularization_type": "none",
        "regularization_value": 0.0,
        "dropout_rate": 0.0,
        "learning_rate": learning_rate,
        "num_epochs": 10,
        "output_activation": "sigmoid"
      }

  plot_results(
    learning_rate_options,
    train_losses,
    val_losses,
    "Learning Rate",
    "Q4(e): Performance vs Learning Rate",
    "q4e_learning_rate.png"
  )

  return best_model, best_params, best_val_loss, train_losses, val_losses


def evaluate_best_model_on_test(best_model, best_params, test_data_directory):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  criterion = nn.MSELoss()

  preprocessing_type = best_params["preprocessing_type"]

  if preprocessing_type == "basic":
    test_dataset = Linnaeus5Dataset(test_data_directory)
  elif preprocessing_type == "imagenet_norm":
    test_transform = transforms.Compose([
      transforms.Resize((32, 32)),
      transforms.ToTensor(),
      transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    test_dataset = Linnaeus5DatasetWithTransform(test_data_directory, test_transform)
  elif preprocessing_type == "minmax_norm":
    test_transform = transforms.Compose([
      transforms.Resize((32, 32)),
      transforms.ToTensor(),
      transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    test_dataset = Linnaeus5DatasetWithTransform(test_data_directory, test_transform)
  else:
    raise ValueError("Unknown preprocessing type")

  test_loader = create_test_loader(test_dataset, batch_size=64)
  test_loss = evaluate_model(best_model.to(device), test_loader, criterion, device)
  return test_loss


def choose_best_overall(results):
  best_result = min(results, key=lambda item: item[2])
  return best_result[0], best_result[1], best_result[2]


def main():
  train_dir = "Linnaeus 5 32X32/train"
  test_dir = "Linnaeus 5 32X32/test"

  print("Starting Q4(a) preprocessing experiment...")
  result_a = experiment_preprocessing(train_dir)

  print("\nStarting Q4(b) batch normalization experiment...")
  result_b = experiment_batchnorm(train_dir)

  print("\nStarting Q4(c) regularization experiment...")
  result_c = experiment_regularization(train_dir)

  print("\nStarting Q4(d) dropout experiment...")
  result_d = experiment_dropout(train_dir)

  print("\nStarting Q4(e) learning rate experiment...")
  result_e = experiment_learning_rate(train_dir)

  best_model, best_params, best_val_loss = choose_best_overall(
    [result_a, result_b, result_c, result_d, result_e]
  )

  test_loss = evaluate_best_model_on_test(best_model, best_params, test_dir)

  print("\n================ FINAL Q4 RESULTS ================")
  print("Best parameters:", best_params)
  print("Best validation loss:", best_val_loss)
  print("Held-out test loss:", test_loss)


if __name__ == "__main__":
  main()