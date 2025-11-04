# Image Classification API 🖼️🔍
> A FastAPI-based REST API for image classification using a TensorFlow model. This service allows for both in-memory and file-based batch image classification.

## 🚀 Features

- 📂 **In-Memory Batch Processing**: Process multiple images stored in memory
- 💾 **File-Based Batch Processing**: Save images to disk for processing larger batches
- 🧠 **Background Cleanup**: Automatic file cleanup after processing
- 🔑 **API Key Authentication**: Secure endpoints with API key verification
- 🏗️ **Class-Based Architecture**: Modular and extensible code structure
- 📝 **Basic Logging**: Simple logging of operations and errors

## ⚙️ Installation

### 📌 Prerequisites

- 🐍 Python 3.8+
- 🤖 TensorFlow 2.x
- 🚀 FastAPI
- 🔥 Uvicorn (for running the server)

### 🛠️ Setup

1. 📥 Clone the repository:
```bash
git clone https://github.com/yourusername/image-classification-api.git
cd image-classification-api
```

2. 🏗️ Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. 📦 Install dependencies:
```bash
pip install -r requirements.txt
```

4. 🔑 Set up environment variables by creating a `.env` file in the project root:
```
APP_NAME=ImageClassificationAPI
VERSION=1.0.0
API_SECRET_KEY=your_secret_key_here
```

## 📂 Project Structure

```
├── 📁 src/
│   ├── 📁 assets/
│   │   ├── 📜 model.keras        # TensorFlow model file
│   │   ├── 📜 idx2label.joblib   # Label mapping dictionary
│   │   └── 📁 downloaded-images/ # Temporary storage for image processing
│   ├── ⚙️ config.py              # Configuration and environment variables
│   ├── 📜 schemas.py             # Pydantic schemas for request/response
│   ├── 🤖 inference.py           # Image classification logic
│   └── 🚀 main.py                # FastAPI application and endpoints
├── 📜 .env                       # Environment variables (create this)
├── 📜 requirements.txt           # Project dependencies
├── 📜 app.log                    # Application logs
└── 📖 README.md                  # This file
```

## 🚀 Running the API

Start the server using Uvicorn:

```bash
uvicorn src.main:app --reload
```

🌐 The API will be available at `http://localhost:8000`. You can access the interactive API documentation at `http://localhost:8000/docs`.

## 🔗 API Endpoints

### 🔐 Authentication

All endpoints require an API key, which should be provided in the `X-API-Key` header.

### 📌 Endpoints

#### ✅ Check API Status
```
GET /
```
Returns the API status, name, and version.

#### 📂 In-Memory Batch Classification
```
POST /classify-batch-memory
```
Classifies multiple images in a single request, keeping all data in memory. Best for smaller batches.

#### 💾 File-Based Batch Classification
```
POST /classify-batch-paths
```
Classifies multiple images by saving them to disk first. Better for larger images or larger batches. Files are automatically deleted after processing.

## 📝 Example Usage

### 📌 cURL Examples

#### 📂 In-Memory Batch Classification
```bash
curl -X POST "http://localhost:8000/classify-batch-memory" \
  -H "X-API-Key: your_secret_key_here" \
  -F "files=@path/to/image1.jpg" \
  -F "files=@path/to/image2.jpg"
```

#### 💾 File-Based Batch Classification
```bash
curl -X POST "http://localhost:8000/classify-batch-paths" \
  -H "X-API-Key: your_secret_key_here" \
  -F "files=@path/to/image1.jpg" \
  -F "files=@path/to/image2.jpg"
```

### 🐍 Python Examples

#### 📂 In-Memory Batch Classification
```python
import requests

url = "http://localhost:8000/classify-batch-memory"
headers = {
    "X-API-Key": "your_secret_key_here"
}

files = [
    ("files", ("image1.jpg", open("path/to/image1.jpg", "rb"), "image/jpeg")),
    ("files", ("image2.jpg", open("path/to/image2.jpg", "rb"), "image/jpeg"))
]

response = requests.post(url, headers=headers, files=files)
print(response.json())
```

#### 💾 File-Based Batch Classification
```python
import requests

url = "http://localhost:8000/classify-batch-paths"
headers = {
    "X-API-Key": "your_secret_key_here"
}

files = [
    ("files", ("image1.jpg", open("path/to/image1.jpg", "rb"), "image/jpeg")),
    ("files", ("image2.jpg", open("path/to/image2.jpg", "rb"), "image/jpeg"))
]

response = requests.post(url, headers=headers, files=files)
print(response.json())
```

📌 Example response:
```json
{
  "predictions": [
    {
      "base_name": "image1.jpg",
      "class_index": 0,
      "class_name": "building",
      "confidence": 95.78
    },
    {
      "base_name": "image2.jpg",
      "class_index": 1,
      "class_name": "forest",
      "confidence": 87.32
    }
  ]
}
```

## 🛠️ Development

### 📦 Adding Dependencies

If you add new dependencies to the project, update the requirements file:

```bash
pip freeze > requirements.txt
```

### 🏗️ Model Configuration

The model and label mapping are loaded from the `assets` directory. Make sure to place your model files there:

- `model.keras`: The TensorFlow model file
- `idx2label.joblib`: A dictionary mapping indices to class labels

### 📝 Logging Configuration

The application uses basic Python logging to track operations:

```python
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
)
```

### 🤖 TensorFlow Logging

To reduce TensorFlow's verbose output and only show important updates, the following configuration is used in `config.py`:

```python
import os
# Silence TensorFlow warnings, only show errors
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 0=all, 1=info, 2=warning, 3=error

import tensorflow as tf
# Configure TensorFlow logger to only show errors
tf.get_logger().setLevel('ERROR')
```

