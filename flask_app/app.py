import base64
from io import BytesIO
from pathlib import Path

import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request
from PIL import Image
from torchvision import models, transforms


APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
OUTPUT_DIR = PROJECT_DIR / "outputs"

CLASS_NAMES = ["non_defective", "defective"]
LABEL_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
INDEX_TO_LABEL = {idx: name for name, idx in LABEL_TO_INDEX.items()}
IMG_SIZE = 224
DROPOUT = 0.25
UNKNOWN_CONFIDENCE_THRESHOLD = 0.75


MODEL_REGISTRY = {
    "blisternet": {
        "display_name": "BlisterNet Custom CNN",
        "path": OUTPUT_DIR / "blisternet_custom_cnn" / "blisternet_custom_cnn_final.pt",
        "kind": "blisternet",
    },
    "resnet18": {
        "display_name": "ResNet18",
        "path": OUTPUT_DIR / "transfer_learning_cnns" / "resnet18" / "resnet18_final.pt",
        "kind": "resnet18",
    },
    "resnet50": {
        "display_name": "ResNet50",
        "path": OUTPUT_DIR / "transfer_learning_cnns" / "resnet50" / "resnet50_final.pt",
        "kind": "resnet50",
    },
    "efficientnet_b0": {
        "display_name": "EfficientNet-B0",
        "path": OUTPUT_DIR / "transfer_learning_cnns" / "efficientnet_b0" / "efficientnet_b0_final.pt",
        "kind": "efficientnet_b0",
    },
    "mobilenet_v2": {
        "display_name": "MobileNetV2",
        "path": OUTPUT_DIR / "transfer_learning_cnns" / "mobilenet_v2" / "mobilenet_v2_final.pt",
        "kind": "mobilenet_v2",
    },
}


app = Flask(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_cache = {}

preprocess = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


@app.after_request
def add_local_dev_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Permissions-Policy"] = "camera=(self)"
    return response


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, dropout=0.10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        x = self.bn2(self.conv2(x))
        return self.relu(x + identity)


class BlisterNet(nn.Module):
    def __init__(self, num_classes=2, dropout=DROPOUT):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.blocks = nn.Sequential(
            ResidualBlock(32, 64, stride=2, dropout=dropout * 0.50),
            ResidualBlock(64, 128, stride=2, dropout=dropout * 0.65),
            ResidualBlock(128, 256, stride=2, dropout=dropout * 0.80),
            ResidualBlock(256, 384, stride=2, dropout=dropout),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(384, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x)
        return self.classifier(x)


def build_transfer_model(kind):
    if kind == "resnet18":
        model = models.resnet18(pretrained=False)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(0.30), nn.Linear(in_features, 2))
    elif kind == "resnet50":
        model = models.resnet50(pretrained=False)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(0.30), nn.Linear(in_features, 2))
    elif kind == "efficientnet_b0":
        model = models.efficientnet_b0(pretrained=False)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(0.30), nn.Linear(in_features, 2))
    elif kind == "mobilenet_v2":
        model = models.mobilenet_v2(pretrained=False)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(0.30), nn.Linear(in_features, 2))
    else:
        raise ValueError(f"Unsupported model kind: {kind}")
    return model


def load_checkpoint(path):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_model(model_key):
    if model_key in model_cache:
        return model_cache[model_key]

    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_key}")

    meta = MODEL_REGISTRY[model_key]
    model_path = meta["path"]
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    checkpoint = load_checkpoint(model_path)
    kind = meta["kind"]
    if kind == "blisternet":
        model = BlisterNet(num_classes=2)
    else:
        model = build_transfer_model(kind)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    threshold = float(checkpoint.get("threshold", 0.5))
    model_cache[model_key] = (model, threshold)
    return model_cache[model_key]


def decode_data_url(data_url):
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    image_bytes = base64.b64decode(data_url)
    return Image.open(BytesIO(image_bytes)).convert("RGB")


def available_models():
    models_out = []
    for key, meta in MODEL_REGISTRY.items():
        models_out.append(
            {
                "key": key,
                "display_name": meta["display_name"],
                "available": meta["path"].exists(),
                "path": str(meta["path"]),
            }
        )
    return models_out


@app.route("/")
def index():
    return render_template("index.html", models=available_models(), device=str(device))


@app.route("/api/models")
def api_models():
    return jsonify({"models": available_models(), "device": str(device)})


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    model_key = payload.get("model")
    image_data = payload.get("image")

    if not model_key:
        return jsonify({"error": "No model selected."}), 400
    if not image_data:
        return jsonify({"error": "No image received from webcam."}), 400

    try:
        model, threshold = load_model(model_key)
        image = decode_data_url(image_data)
        tensor = preprocess(image).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            prob_defective = float(probs[LABEL_TO_INDEX["defective"]].item())

        pred_index = int(prob_defective >= threshold)
        pred_label = INDEX_TO_LABEL[pred_index]
        predicted_probability = prob_defective if pred_label == "defective" else 1.0 - prob_defective

        if predicted_probability < UNKNOWN_CONFIDENCE_THRESHOLD:
            pred_label = "unknown"

        return jsonify(
            {
                "model": MODEL_REGISTRY[model_key]["display_name"],
                "prediction": pred_label,
                "prob_defective": prob_defective,
                "prob_non_defective": 1.0 - prob_defective,
                "confidence": predicted_probability,
                "unknown_confidence_threshold": UNKNOWN_CONFIDENCE_THRESHOLD,
                "threshold": threshold,
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
