import torch
from torchvision import transforms
from PIL import Image
import os
import random
from collections import Counter

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"Loading model on {device}...")
model = torch.load('d:/dataset/Brain-Tumor-Image-Classification/brain_tumor_mobilenet_classifier.pt', map_location=device, weights_only=False)
model.eval()

img_transforms = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.CenterCrop((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

classes = ['brain_glioma', 'brain_menin', 'brain_tumor']
base_dir = r"d:\dataset\archive\Brain_Cancer raw MRI data\Brain_Cancer"

test_files = []
for c in classes:
    class_dir = os.path.join(base_dir, c)
    files = [f for f in os.listdir(class_dir) if f.endswith('.jpg') and 'Copy' not in f]
    selected = random.sample(files, 50)
    for f in selected:
        test_files.append((c, os.path.join(class_dir, f)))

print(f"\n--- Testing Model Predictions on {len(test_files)} random images ---")
results = []
correct = 0

for true_class, fpath in test_files:
    image = Image.open(fpath).convert('RGB')
    tensor = img_transforms(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor)
        pred_idx = torch.argmax(output, 1).item()
    
    pred_class = classes[pred_idx]
    results.append(pred_class)
    if pred_class == true_class:
        correct += 1

print(f"\nAccuracy on random sample: {100 * correct / len(test_files):.2f}%")
print("Prediction Distribution:")
print(Counter(results))
