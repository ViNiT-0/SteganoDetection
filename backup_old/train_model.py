import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import os

# --- 1. The Architecture ---
class StegoNet(nn.Module):
    def __init__(self):
        super(StegoNet, self).__init__()
        # High-Pass Filter Layer to catch LSB noise
        self.hp_filter = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        self.hp_filter.weight.data = torch.tensor([[[[-1., -1., -1.], [-1., 8., -1.], [-1., -1., -1.]]]])
        
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),	
            nn.ReLU(),
            nn.MaxPool2d(2), # 64x64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2), # 32x32
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 32 * 32, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.hp_filter(x)
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

# --- 2. Training Setup ---
def train():
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
	transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # Assumes your folders are data/clean and data/stego
    dataset = datasets.ImageFolder('data/train', transform=transform)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, _ = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    loader = torch.utils.data.DataLoader(train_dataset, batch_size=8, shuffle=True)
    
    model = StegoNet()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.00001)

    print("Starting Training...")
    for epoch in range(10):  # 10 epochs is enough for a small DIY dataset
        total_loss = 0
        for i, (images, labels) in enumerate(loader):
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        print(f"Epoch [{epoch+1}/10], Loss: {total_loss/len(loader):.4f}")

    torch.save(model.state_dict(), 'stego_model.pth')
    print("Training Complete! Saved as 'stego_model.pth'")

if __name__ == "__main__":
    train()
