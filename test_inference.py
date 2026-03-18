import torch
from torchvision import transforms
from PIL import Image
import os
import torch.nn.functional as F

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

test_files = [
    (classes[0], os.path.join(base_dir, classes[0], 'brain_glioma_0001.jpg')),
    (classes[1], os.path.join(base_dir, classes[1], 'brain_menin_0001.jpg')),
    (classes[2], os.path.join(base_dir, classes[2], 'brain_tumor_0001.jpg')),
]

print("\n--- Testing Model Predictions ---")
for true_class, fpath in test_files:
    if not os.path.exists(fpath):
        print(f"File not found: {fpath}")
        continue
        
    image = Image.open(fpath).convert('RGB')
    tensor = img_transforms(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(tensor)
        probs = F.softmax(output, dim=1)[0]
        pred_idx = torch.argmax(probs).item()
        
    print(f"\nTrue Class: {true_class}")
    print(f"Predicted Class: {classes[pred_idx]}")
    print(f"Probabilities: Glioma: {probs[0]:.4f}, Menin: {probs[1]:.4f}, Tumor: {probs[2]:.4f}")
    
