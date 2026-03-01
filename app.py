"""
app.py  –  Flask backend for StegoScan UI.

Install:  pip install flask pillow torch torchvision
Run:      python app.py
Open:     http://localhost:5000
"""

import io
import os
import torch
import torch.nn as nn
from flask import Flask, request, jsonify, send_from_directory
from PIL import Image
from torchvision import transforms

app = Flask(__name__, static_folder='.', static_url_path='')

# ─────────────────────────────────────────────
#  Model  (must match train_model.py)
# ─────────────────────────────────────────────

class StegoNet(nn.Module):
    HP_KERNEL = torch.tensor(
        [[[[-1., -1., -1.],
           [-1.,  8., -1.],
           [-1., -1., -1.]]]]
    )

    def __init__(self):
        super().__init__()
        self.hp_filter = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        self.hp_filter.weight.data = self.HP_KERNEL.clone()
        for p in self.hp_filter.parameters():
            p.requires_grad = False

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Dropout2d(0.1),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Dropout2d(0.1),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 16 * 16, 256), nn.ReLU(inplace=True), nn.Dropout(0.4),
            nn.Linear(256, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        x = self.hp_filter(x)
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# ─────────────────────────────────────────────
#  Load model once at startup
# ─────────────────────────────────────────────
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps"  if torch.backends.mps.is_available() else
    "cpu"
)

MODEL_PATH = os.environ.get("MODEL_PATH", "stego_model_best.pth")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = "stego_model.pth"

model = None
if os.path.exists(MODEL_PATH):
    model = StegoNet().to(DEVICE)
    try:
        state = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    except TypeError:
        state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    print(f"✓ Model loaded from {MODEL_PATH}  (device: {DEVICE})")
else:
    print(f"[WARN] No model file found. Running in demo mode.")

TRANSFORM = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


# ─────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')


@app.route('/analyse', methods=['POST'])
def analyse():
    if 'image' not in request.files:
        return jsonify(error='No image uploaded'), 400

    file = request.files['image']
    try:
        img = Image.open(io.BytesIO(file.read()))
    except Exception as e:
        return jsonify(error=f'Cannot open image: {e}'), 400

    if model is None:
        # Demo mode — random response
        import random
        is_stego  = random.random() > 0.5
        conf      = 75 + random.random() * 23
        clean_p   = (100 - conf) if is_stego else conf
        stego_p   = conf if is_stego else (100 - conf)
        return jsonify(prediction=1 if is_stego else 0,
                       clean_prob=round(clean_p, 2),
                       stego_prob=round(stego_p, 2),
                       demo=True)

    # Real inference
    tensor = TRANSFORM(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0]
        pred   = probs.argmax().item()

    return jsonify(
        prediction=pred,
        clean_prob=round(probs[0].item() * 100, 2),
        stego_prob=round(probs[1].item() * 100, 2),
        model=MODEL_PATH,
        device=str(DEVICE),
        demo=False,
    )


if __name__ == '__main__':
    print("StegoScan server starting at http://localhost:5000")
    app.run(debug=True, port=5000)
