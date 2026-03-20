# q3_experiments.py
import copy
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt

from assignment4 import Linnaeus5Dataset


class ExperimentAutoencoder(nn.Module):
  def __init__(self, encoding_channels=64, num_layers=3):
    super().__init__()

    self.encoding_channels = encoding_channels
    self.num_layers = num_layers

    channels = []

    if num_layers == 2:
      channels = [16, encoding_channels]
    elif num_layers == 3:
      channels = [16, 32, encoding_channels]
    elif num_layers == 4:
      channels = [16, 32, 64, encoding_channels]
    else:
      raise ValueError("num_layers must be 2, 3, or 4")

    encoder_layers = []
    in_channels = 3

    for out_channels in channels:
      encoder_layers.append(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
      )
      encoder_layers.append(nn.ReLU())
      in_channels = out_channels

    decoder_layers = []
    reversed_channels = list(reversed(channels))

    for i in range(len(reversed_channels) - 1):
      decoder_layers.append(
        nn.ConvTranspose2d(
          reversed_channels[i],
          reversed_channels[i + 1],
          kernel_size=3,
          stride=2,
          padding=1,
          output_padding=1
        )
      )
      decoder_layers.append(nn.ReLU())

    decoder_layers.append(
      nn.ConvTranspose2d(
        reversed_channels[-1],
        3,
        kernel_size=3,
        stride=2,
        padding=1,
        output_padding=1
      )
    )
    decoder_layers.append(nn.Sigmoid())

    self.encoder = nn.Sequential(*encoder_layers)
    self.decoder = nn.Sequential(*decoder_layers)

  def forward(self, x):
    x = self.encoder(x)
    x = self.decoder(x)
    return x


def create_train_validation_loaders(training_data_directory, batch_size=64):
  full_dataset = Linnaeus5Dataset(training_data_directory)

  torch.manual_seed(0)

  validation_size = max(1, int(0.2 * len(full_dataset)))
  training_size = len(full_dataset) - validation_size

  if training_size == 0:
    training_size = len(full_dataset) - 1
    validation_size = 1

  training_dataset, validation_dataset = random_split(
    full_dataset, [training_size, validation_size]
  )

  training_loader = DataLoader(training_dataset, batch_size=batch_size, shuffle=True)
  validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)

  return training_loader, validation_loader, training_dataset, validation_dataset


def create_test_loader(test_data_directory, batch_size=64):
  test_dataset = Linnaeus5Dataset(test_data_directory)
  test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
  return test_loader, test_dataset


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


def train_autoencoder(
  training_data_directory,
  encoding_channels=64,
  num_layers=3,
  num_epochs=10,
  learning_rate=0.001,
  batch_size=64
):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

  training_loader, validation_loader, training_dataset, validation_dataset = create_train_validation_loaders(
    training_data_directory, batch_size=batch_size
  )

  model = ExperimentAutoencoder(
    encoding_channels=encoding_channels,
    num_layers=num_layers
  ).to(device)

  criterion = nn.MSELoss()
  optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

  for epoch in range(num_epochs):
    model.train()

    for x, y in training_loader:
      x = x.to(device)
      y = y.to(device)

      optimizer.zero_grad()
      outputs = model(x)
      loss = criterion(outputs, y)
      loss.backward()
      optimizer.step()

  training_performance = evaluate_model(model, training_loader, criterion, device)
  validation_performance = evaluate_model(model, validation_loader, criterion, device)

  return model, training_performance, validation_performance


def plot_results(x_values, train_losses, val_losses, x_label, title, filename):
  plt.figure(figsize=(8, 5))
  plt.plot(x_values, train_losses, marker='o', label='Training Loss')
  plt.plot(x_values, val_losses, marker='o', label='Validation Loss')
  plt.xlabel(x_label)
  plt.ylabel('Reconstruction Loss (MSE)')
  plt.title(title)
  plt.legend()
  plt.grid(True)
  plt.tight_layout()
  plt.savefig(filename)
  plt.close()


def experiment_encoding_size(training_data_directory):
  encoding_sizes = [16, 32, 64, 128]
  train_losses = []
  val_losses = []

  best_model = None
  best_params = None
  best_val_loss = float("inf")

  for encoding_size in encoding_sizes:
    model, train_loss, val_loss = train_autoencoder(
      training_data_directory,
      encoding_channels=encoding_size,
      num_layers=3,
      num_epochs=10
    )

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print("Encoding size =", encoding_size,
          "| train loss =", train_loss,
          "| val loss =", val_loss)

    if val_loss < best_val_loss:
      best_val_loss = val_loss
      best_model = copy.deepcopy(model)
      best_params = {
        "encoding_channels": encoding_size,
        "num_layers": 3,
        "num_epochs": 10
      }

  plot_results(
    encoding_sizes,
    train_losses,
    val_losses,
    "Encoding Size (channels)",
    "Q3(a): Performance vs Encoding Size",
    "q3a_encoding_size.png"
  )

  return best_model, best_params, best_val_loss, train_losses, val_losses


def experiment_num_layers(training_data_directory):
  layer_options = [2, 3, 4]
  train_losses = []
  val_losses = []

  best_model = None
  best_params = None
  best_val_loss = float("inf")

  for num_layers in layer_options:
    model, train_loss, val_loss = train_autoencoder(
      training_data_directory,
      encoding_channels=64,
      num_layers=num_layers,
      num_epochs=10
    )

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print("Num layers =", num_layers,
          "| train loss =", train_loss,
          "| val loss =", val_loss)

    if val_loss < best_val_loss:
      best_val_loss = val_loss
      best_model = copy.deepcopy(model)
      best_params = {
        "encoding_channels": 64,
        "num_layers": num_layers,
        "num_epochs": 10
      }

  plot_results(
    layer_options,
    train_losses,
    val_losses,
    "Number of Convolutional Layers",
    "Q3(b): Performance vs Number of Layers",
    "q3b_num_layers.png"
  )

  return best_model, best_params, best_val_loss, train_losses, val_losses


def experiment_num_epochs(training_data_directory):
  epoch_options = [5, 10, 15, 20]
  train_losses = []
  val_losses = []

  best_model = None
  best_params = None
  best_val_loss = float("inf")

  for num_epochs in epoch_options:
    model, train_loss, val_loss = train_autoencoder(
      training_data_directory,
      encoding_channels=64,
      num_layers=3,
      num_epochs=num_epochs
    )

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print("Num epochs =", num_epochs,
          "| train loss =", train_loss,
          "| val loss =", val_loss)

    if val_loss < best_val_loss:
      best_val_loss = val_loss
      best_model = copy.deepcopy(model)
      best_params = {
        "encoding_channels": 64,
        "num_layers": 3,
        "num_epochs": num_epochs
      }

  plot_results(
    epoch_options,
    train_losses,
    val_losses,
    "Number of Epochs",
    "Q3(c): Performance vs Number of Epochs",
    "q3c_num_epochs.png"
  )

  return best_model, best_params, best_val_loss, train_losses, val_losses


def evaluate_best_model_on_test(model, test_data_directory):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  criterion = nn.MSELoss()

  test_loader, test_dataset = create_test_loader(test_data_directory, batch_size=64)
  test_loss = evaluate_model(model.to(device), test_loader, criterion, device)

  return test_loss


def choose_best_overall(result_a, result_b, result_c):
  candidates = [result_a, result_b, result_c]

  best_result = min(candidates, key=lambda item: item[2])
  best_model = best_result[0]
  best_params = best_result[1]
  best_val_loss = best_result[2]

  return best_model, best_params, best_val_loss


def main():
  train_dir = "Linnaeus 5 32X32/train"
  test_dir = "Linnaeus 5 32X32/test"

  print("Starting Q3(a) encoding size experiment...")
  result_a = experiment_encoding_size(train_dir)

  print("\nStarting Q3(b) number of layers experiment...")
  result_b = experiment_num_layers(train_dir)

  print("\nStarting Q3(c) number of epochs experiment...")
  result_c = experiment_num_epochs(train_dir)

  best_model, best_params, best_val_loss = choose_best_overall(
    result_a, result_b, result_c
  )

  test_loss = evaluate_best_model_on_test(best_model, test_dir)

  print("\n================ FINAL Q3 RESULTS ================")
  print("Best parameters:", best_params)
  print("Best validation loss:", best_val_loss)
  print("Held-out test loss:", test_loss)


if __name__ == "__main__":
  main()