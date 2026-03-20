# Name this file assignment4.py when you submit
import torch
import os
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

# PyTorch dataset for the Linnaeus 5 dataset
class Linnaeus5Dataset(torch.utils.data.Dataset):

  def __init__(self, dataset_directory):
    # dataset_directory is the full path to the directory containing the dataset
    self.dataset_directory = dataset_directory
    self.image_paths = []

    self.transform = transforms.Compose([
      transforms.Resize((32, 32)),
      transforms.ToTensor()
    ])

    valid_extensions = (".jpg", ".jpeg", ".png")

    for root, _, files in os.walk(self.dataset_directory):
      for file_name in files:
        if file_name.lower().endswith(valid_extensions):
          full_path = os.path.join(root, file_name)
          try:
            with Image.open(full_path) as img:
              img.verify()
            self.image_paths.append(full_path)
          except (UnidentifiedImageError, OSError, IOError):
            continue
    # Return nothing    

  def __len__(self):
    num_samples = len(self.image_paths)
    # num_samples is the total number of samples in the dataset
    return num_samples


  def __getitem__(self, index):
    # index is the index of the sample to be retrieved
    image_path = self.image_paths[index]

    try:
      image = Image.open(image_path).convert("RGB")
      x = self.transform(image)
    except (UnidentifiedImageError, OSError, IOError):
      x = torch.zeros((3, 32, 32), dtype=torch.float32)
      
    y = x
    # x is one sample of data
    # y is the same sample of data
    return x, y

class CNNAutoencoder(nn.Module):

  def __init__(self):
    super().__init__()

    self.encoder = nn.Sequential(
      nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
      nn.ReLU(),
      nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
      nn.ReLU(),
      nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
      nn.ReLU()
    )

    self.decoder = nn.Sequential(
      nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
      nn.ReLU(),
      nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
      nn.ReLU(),
      nn.ConvTranspose2d(16, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
      nn.Sigmoid()
    )

  def forward(self, x):
    x = self.encoder(x)
    x = self.decoder(x)
    return x

# A function that creates a cnn autoencoder model for images from the Linnaeus 5 dataset
def linnaeus5_autoencoder(training_data_directory):
  # training_data_directory is the path to a directory containing the training data
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

  training_loader = DataLoader(training_dataset, batch_size=64, shuffle=True)
  validation_loader = DataLoader(validation_dataset, batch_size=64, shuffle=False)

  model = CNNAutoencoder().to(device)

  criterion = nn.MSELoss()
  optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

  num_epochs = 10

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

  model.eval()

  total_training_loss = 0.0
  with torch.no_grad():
    for x, y in training_loader:
      x = x.to(device)
      y = y.to(device)
      outputs = model(x)
      loss = criterion(outputs, y)
      total_training_loss += loss.item() * x.size(0)

  training_performance = total_training_loss / len(training_dataset)

  total_validation_loss = 0.0
  with torch.no_grad():
    for x, y in validation_loader:
      x = x.to(device)
      y = y.to(device)
      outputs = model(x)
      loss = criterion(outputs, y)
      total_validation_loss += loss.item() * x.size(0)

  validation_performance = total_validation_loss / len(validation_dataset)
  
  # model is a trained cnn autoencoder model for this task
  # training_performance is the performance of the model on the training set
  # validation_performance is the performance of the model on the validation set
  return model, training_performance, validation_performance
