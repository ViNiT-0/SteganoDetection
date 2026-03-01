import os
import cv2
import numpy as np

def encode_lsb_random(image):
    """Fills the image with random bits to simulate a full payload."""
    flat_img = image.flatten()
    # Generate random 0s and 1s for the entire image size
    # This makes the detection task clear for the AI
    random_bits = np.random.randint(0, 2, size=flat_img.shape)
    
    # Apply LSB: Clear the 0th bit and OR with random bit
    stego_flat = (flat_img & 254) | random_bits.astype(np.uint8)
    return stego_flat.reshape(image.shape)

# Folder Setup
os.makedirs('data/train/clean', exist_ok=True)
os.makedirs('data/train/stego', exist_ok=True)

raw_path = 'raw_images'
# Get all .pgm files (BOSSBase format)
files = [f for f in os.listdir(raw_path) if f.endswith('.pgm') or f.endswith('.jpg')]

print(f"Found {len(files)} images. Starting conversion...")

for i, filename in enumerate(files):
    # BOSSBase is grayscale, so we read as-is
    img = cv2.imread(os.path.join(raw_path, filename), cv2.IMREAD_GRAYSCALE)
    if img is None: continue
    
    # Resize to 128x128 to save training time
    img_resized = cv2.resize(img, (128, 128))
    
    # Save Clean
    cv2.imwrite(f'data/train/clean/boss_{i}.png', img_resized)
    
    # Save Stego (Random LSB noise)
    stego_img = encode_lsb_random(img_resized.copy())
    cv2.imwrite(f'data/train/stego/boss_{i}.png', stego_img)
    
    if i % 100 == 0:
        print(f"Progress: {i}/{len(files)}")

print("Done! Your dataset is ready in the 'data/train' folder.")
