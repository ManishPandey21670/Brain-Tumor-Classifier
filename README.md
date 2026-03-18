# Brain Tumor Image Classification

This project is a complete end-to-end AI application for classifying brain tumors from MRI images. It features a custom-trained PyTorch deep learning model, a Python Flask REST API backend, and a modern React/Next.js frontend.

## 🌟 Key Components

### 1. Model Training (`train_model.py`)
A comprehensive script for training a custom image classifier based on the **MobileNetV2** architecture.
- **Dataset**: Trains on ~6,000 Brain Cancer MRI images across 3 classes (`brain_glioma`, `brain_menin`, `brain_tumor`).
- **Features**: Data cleaning (filters out duplicates), data augmentation (rotations, color jitter, affine transforms), and early stopping.
- **Output**: Saves the fine-tuned model weights to `brain_tumor_mobilenet_classifier.pt` and generates a training history plot (`training_history.png`).

### 2. Model Evaluation (`eval_dataset.py`)
A standalone utility for testing the trained model's performance on a random sample of unseen images.
- Loads the saved model and randomly selects a balanced set of images from the dataset.
- Computes overall accuracy and prints out the prediction distribution.

### 3. Backend API (`app.py`)
A lightweight **Flask** server that loads the trained PyTorch model and exposes it via a RESTful API.
- Re-implements the exact image preprocessing pipeline used during training.
- Exposes a `POST /predict` endpoint for making inference on newly uploaded images.
- Implements CORS to easily integrate with the frontend application.

### 4. Modern Frontend (`frontend/`)
A responsive and interactive user interface built with **React** and **Next.js**.
- Allows users to seamlessly upload an MRI image and preview it.
- Communicates with the Flask backend to fetch prediction results.
- Displays the predicted class, confidence percentage, and a breakdown of all class probabilities.
- Built using **Tailwind CSS**, **Framer Motion** for animations, and **Lucide React** for icons.

---

## 🚀 Setup & Installation

### Prerequisites
- **Python 3.8+**
- **Node.js 18+**

### Backend Setup
1. Open a terminal and navigate to the project root directory.
2. Install the required Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(We recommend doing this inside a virtual environment).*

### Frontend Setup
1. Open a new terminal and navigate to the `frontend/` directory:
   ```bash
   cd frontend
   ```
2. Install the Node.js packages:
   ```bash
   npm install
   ```
   *(or `yarn install` / `pnpm install`)*

---

## 💻 Usage

### Running the App Locally

To use the complete application, you will need to start both the backend server and the frontend development server simultaneously.

**1. Start the Flask Backend:**
```bash
# From the project root
python app.py
```
*The API will start running on `http://localhost:8000`.*

**2. Start the Next.js Frontend:**
```bash
# From the frontend/ directory
npm run dev
```
*The web interface will be available at `http://localhost:3000`.*

### Retraining the Model
If you want to train the model from scratch on your own dataset or tweak the hyperparameters:
1. Update `DATA_DIR` inside `train_model.py` to point to your dataset directory.
2. Run the training script:
   ```bash
   python train_model.py
   ```
3. A new `brain_tumor_mobilenet_classifier.pt` file will be generated.

### Testing/Evaluating
To test the currently saved model on a subset of data quickly:
```bash
python eval_dataset.py
```

---

## 🔌 API Reference

### `POST /predict`
Upload an image to get model predictions.

**Request:**
- Content-Type: `multipart/form-data`
- Body payload key: `image` (The image file)

**Response (JSON):**
```json
{
  "prediction": "Brain Glioma",
  "confidence": 98.45,
  "all_probabilities": {
    "Brain Glioma": 98.45,
    "Brain Menin": 1.05,
    "Brain Tumor": 0.50
  },
  "success": true
}
```
