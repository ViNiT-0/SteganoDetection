import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import sys
import os

# --- 1. The Architecture (Must match your 1-channel training exactly) ---
class StegoNet(nn.Module):
    def __init__(self):
        super(StegoNet, self).__init__()
        # High-Pass Filter for 1-channel grayscale
        self.hp_filter = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        self.hp_filter.weight.data = torch.tensor([[[[-1., -1., -1.], [-1., 8., -1.], [-1., -1., -1.]]]])
        
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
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

# --- 2. Detection Logic ---
def detect(image_path):
    # Check if model exists
    if not os.path.exists('stego_model.pth'):
        print("Error: 'stego_model.pth' not found. Train the model first.")
        return

    # Load Model
    model = StegoNet()
    model.load_state_dict(torch.load('stego_model.pth', map_location=torch.device('cpu')))
    model.eval()

    # Prepare Image (Matching the specific training transforms)
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    try:
        img = Image.open(image_path)
        img_tensor = transform(img).unsqueeze(0)
    except Exception as e:
        print(f"Error opening image: {e}")
        return

    # Predict
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.softmax(output, dim=1)
        prediction = torch.argmax(probabilities, dim=1).item()
    
    classes = ['CLEAN', 'STEGO (HIDDEN DATA)']
    confidence = probabilities[0][prediction].item() * 100

    print(f"\n" + "="*30)
    print(f"   STEGANOGRAPHY ANALYSIS   ")
    print(f"="*30)
    print(f"File:       {os.path.basename(image_path)}")
    print(f"Result:     {classes[prediction]}")
    print(f"Confidence: {confidence:.2f}%")
    print(f"="*30 + "\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 detect.py <path_to_image>")
    else:
        detect(sys.argv[1])
