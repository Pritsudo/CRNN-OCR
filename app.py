import gradio as gr
import onnxruntime as ort
import numpy as np
import cv2

# Character Sets
CHARSET_RESNET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
CHARSET_DEEPCRNN = "0123456789abcdefghijklmnopqrstuvwxyz"

# Model Configurations
MODEL_CONFIG = {
    "ResNet_SE": {
        "width": 128,
        "charset": CHARSET_RESNET,
        "path": "resnet_se_32_128.onnx"
    },
    "DeepCRNN": {
        "width": 100,
        "charset": CHARSET_DEEPCRNN,
        "path": "deepcrnn_32_100.onnx"
    }
}

# Load Models
sessions = {}
input_names = {}

for model_name, config in MODEL_CONFIG.items():
    session = ort.InferenceSession(config["path"])
    sessions[model_name] = session
    input_names[model_name] = session.get_inputs()[0].name

# Preprocessing
def preprocess(image, img_width, img_height=32):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = cv2.resize(image, (img_width, img_height))
    image = image.astype(np.float32) / 255.0
    image = (image - 0.5) / 0.5
    image = np.expand_dims(image, axis=(0,1))
    return image

def decode(preds, charset):
    idx2char = {i+1: c for i, c in enumerate(charset)}

    preds = preds.argmax(2)
    texts = []

    for pred in preds:
        string_out = ""
        prev = 0
        for p in pred:
            p = p.item()
            if p != prev and p != 0:
                string_out += idx2char.get(p, "")
            prev = p
        texts.append(string_out)

    return texts

# Prediction
def predict(image, model_type):
    config = MODEL_CONFIG[model_type]
    width = config["width"]
    charset = config["charset"]
    session = sessions[model_type]
    input_name = input_names[model_type]

    image = preprocess(image, img_width=width)
    outputs = session.run(None, {input_name: image})
    prediction = decode(outputs[0], charset)
    return prediction[0]

# Gradio Interface
hf = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="numpy", label="Upload Image"),
        gr.Radio(["ResNet_SE", "DeepCRNN"], value="ResNet_SE", label="Select Model")
    ],
    outputs=gr.Textbox(label="Predicted Text"),
    title="OCR (ONNX Deployment)",
    description="Upload an image and select model for OCR inference."
)

hf.launch()