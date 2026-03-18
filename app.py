from flask import Flask, request, render_template, jsonify
from flask_cors import CORS
import torch, warnings
warnings.filterwarnings('ignore')
from torchvision import transforms
from PIL import Image


if torch.backends.mps.is_available():
    print("Running on MPS device")
    device = torch.device('mps')
elif torch.cuda.is_available():
    print("Running on CUDA device")
    device = torch.device('cuda')
else:
    print("Running on CPU")
    device = torch.device('cpu')

app = Flask(__name__)
CORS(app)

# Load trained model
model = torch.load('brain_tumor_mobilenet_classifier.pt', map_location=device, weights_only=False)
model.eval()  # Set model to evaluation mode

labels_dict = {'brain_glioma': 0, 'brain_menin': 1, 'brain_tumor': 2}
labels_dict = {v: k for k, v in labels_dict.items()}

# Define image preprocessing transformations
img_transforms = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.CenterCrop((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # Normalize image to match model's input requirements
])
@app.route("/")
def home():
    return render_template('index.html')

@app.route("/predict",methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        if 'image' not in request.files:
            return jsonify({'error': 'No image file uploaded'}), 400
        # Get uploaded image file
        image_file = request.files['image']

        if image_file.filename == '':
            return jsonify({'error': 'No image file selected'}), 400
        
        try:
            image = Image.open(image_file).convert('RGB')
            # Open and preprocess the image
            transformed_img = img_transforms(image).unsqueeze(0).to(device)

            # Make prediction using the trained model
            with torch.no_grad():
                output = model(transformed_img)
                probs = torch.nn.functional.softmax(output, dim=1)[0]
                prediction = torch.max(output,1)[1]
                predicted_label = labels_dict[prediction.item()]
                confidence = probs[prediction.item()].item()
                
                # Format all probabilities
                all_probs = {
                    str(' '.join(str(labels_dict[i]).split('_'))).title(): round(probs[i].item() * 100, 2)
                    for i in range(len(labels_dict))
                }

            predicted_label = str(' '.join(str(predicted_label).split('_'))).title()
            return jsonify({
                'prediction': predicted_label, 
                'confidence': round(confidence * 100, 2),
                'all_probabilities': all_probs,
                'success': True
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(port=8000)