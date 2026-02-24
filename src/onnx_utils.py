import argparse
import os
import cv2
import torch
import numpy as np
import onnxruntime as ort

from model import CRNN, DCRNN, DEEPCRNN, ResNet18_SE_CRNN, RESNETCRNN

# CHARSET = "0123456789abcdefghijklmnopqrstuvwxyz"
CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
idx2char = {i+1: c for i, c in enumerate(CHARSET)}
NUM_CLASSES = len(CHARSET) + 1  # +1 for CTC blank


# Argument Parser
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--mode", required=True,
                        choices=["export", "infer"],
                        help="export or infer")

    parser.add_argument("--model_type",
                        choices=["crnn", "dcrnn", "deepcrnn", "resnet_se"],
                        help="Required for export mode")

    parser.add_argument("--weights",
                        help="Path to .pth (required for export)")

    parser.add_argument("--onnx_model",
                        help="Path to .onnx (required for infer)")

    parser.add_argument("--image",
                        help="Image path (required for infer)")

    parser.add_argument("--width", type=int,
                        choices=[100, 128, 256],
                        required=True)

    parser.add_argument("--height", type=int, default=32)

    parser.add_argument("--batch_size", type=int, default=1)

    return parser.parse_args()

# Load Model
def load_model(model_type, height, width):
    if model_type == "crnn":
        return CRNN(NUM_CLASSES)

    elif model_type == "dcrnn":
        return DCRNN(NUM_CLASSES)

    elif model_type == "deepcrnn":
        return DEEPCRNN(
            img_channel=1,
            img_height=height,
            img_width=width,
            num_class=NUM_CLASSES
        )
    
    elif model_type == "resnet_se":
        return ResNet18_SE_CRNN(num_classes=NUM_CLASSES)
    
    else:
        raise ValueError("Invalid model type")

# Using decode here because different charset was creating conflict(Upper and lowercase based finetuning)
def decode(preds):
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

# Export to ONNX
def export_to_onnx(args):
    print("🔹 Loading PyTorch model...")

    model = load_model(args.model_type,
                       args.height,
                       args.width)

    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    checkpoint = torch.load(args.weights, map_location="cpu")

    if "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    print("✅ Weights loaded")

    dummy_input = torch.randn(
        args.batch_size,
        1,
        args.height,
        args.width
    )

    output_dir = "../onnx_models"
    os.makedirs(output_dir, exist_ok=True)
    onnx_path = os.path.join(output_dir, f"{args.model_type}_{args.height}_{args.width}.onnx")

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"}
        }
    )
    print(f"✅ ONNX model exported → {onnx_path}")

# Preprocess Image
def preprocess_image(img_path, height, width):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise ValueError("Image not found")

    img = cv2.resize(img, (width, height))

    img = img.astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5

    img = np.expand_dims(img, axis=0)  # channel
    img = np.expand_dims(img, axis=0)  # batch

    return img


# ONNX Inference
def run_inference(args):
    print("🔹 Loading ONNX model...")
    session = ort.InferenceSession(args.onnx_model)

    img = preprocess_image(args.image,
                           args.height,
                           args.width)

    input_name = session.get_inputs()[0].name

    outputs = session.run(None, {input_name: img})

    preds = outputs[0]

    texts = decode(preds)

    print("\n✅ Prediction:")
    print(texts[0])


def main():
    args = parse_args()

    if args.mode == "export":
        if not args.model_type or not args.weights:
            raise ValueError("model_type and weights required for export")
        export_to_onnx(args)

    elif args.mode == "infer":
        if not args.onnx_model or not args.image:
            raise ValueError("onnx_model and image required for infer")
        run_inference(args)


if __name__ == "__main__":
    main()