# 📝 OCR

This project implements multiple deep learning architectures for **OCR** using CRNN-based models.\
The models are trained on the Synth90k dataset and fine-tuned on the
IIIT5K Words dataset to improve real-world OCR performance.

------------------------------------------------------------------------

## 📌 Datasets Used

### 1. Synth90k

-   Large-scale synthetic word dataset
-   Used for primary training
-   Helps model generalize better due to massive data availability

### 2. IIIT5K Words

-   Real-world scene text dataset
-   Smaller dataset
-   Used for fine-tuning pretrained model

------------------------------------------------------------------------

## 🔤 Character Set

    0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz

The output layer size of the model is based on this character set.

------------------------------------------------------------------------

## 📊 Data Preprocessing

-   Verified character set for both datasets.
-   Created custom Train / Validation / Test CSV splits.
-   Model was first trained on Synth90k and then fine-tuned on IIIT5K
    Words.

------------------------------------------------------------------------

## 🏗️ Model Architectures Explored

-   CRNN
-   Deep CRNN
-   ResNet + CRNN
-   ResNet + SE Block + CRNN
-   Custom CNN variants

------------------------------------------------------------------------

## 🚀 Training & Evaluation

### 🔹 Training on Synth90k

Update configuration: 
1. Run name 
2. Image height and width 
3. Hyperparameters (batch size, learning rate, etc.) 
4. Resume flag (if resuming training)

Run:

``` bash
python main.py
```

------------------------------------------------------------------------

### 🔹 Fine-Tuning on IIIT5K

Update configuration: 
1. Run name 
2. Pretrained model weights path 
3. Image height and width (same as training) 
4. Hyperparameters

Run:

``` bash
python finetune.py
```

------------------------------------------------------------------------

## 📈 Synth90k Training Results

  Run    Architecture                 Accuracy
  ------ ---------------------------- ---------------------
1.  run2   CRNN                         75.32% (Test)
2.  run3   Different CNN Architecture   79.57% (Test)
3.  run5   Deep CRNN                    79.35% (Test)
4.  run6   ResNet + CRNN                83.15% (Validation)
5.  run7   ResNet + SE Block            81.45% (Validation)

------------------------------------------------------------------------

## 🎯 Fine-Tuning Results on IIIT5K

### Case Sensitive Training

  Run             Architecture               Test Accuracy
  --------------- -------------------------- ---------------
1.  finetune_run1   ResNet + SE Block + CRNN   86.60%
2.  finetune_run2   ResNet + CRNN              82%
3.  finetune_run3   CRNN                       80%

------------------------------------------------------------------------

### Lowercase Alphabets Only

  Run             Architecture   Test Accuracy
  --------------- -------------- ---------------
1.  finetune_run4   Deep CRNN      89.80%

------------------------------------------------------------------------

## 🏆 Final Best Models

-   Deep CRNN (finetune_run4) → 89.80% Test Accuracy\
-   ResNet + SE Block (finetune_run1) → 86.60% Test Accuracy

------------------------------------------------------------------------

## 🔄 ONNX Conversion

### Export to ONNX

``` bash
cd src
python3 onnx_utils.py --mode export --model_type resnet_se --weights ../finetune_runs/finetune_run1/finetuned_model.pth --width 128
```

### Inference using ONNX

``` bash
cd src
python onnx_utils.py --mode infer --onnx_model ../onnx_models/resnet_se_32_128.onnx --image test.jpg --width 128
```

## 🚀 Live Deployment (Hugging Face)

The trained ONNX models are deployed on Hugging Face Spaces for real-time inference.

🔗 **Live Demo:**  
https://huggingface.co/spaces/pritsudo/CRNN-OCR

> The Space includes **two models for inference inside a single application**:
> - ResNet + SE Block + CRNN (Image Width: 128, Case Sensitive)
> - Deep CRNN (Image Width: 100, Lowercase Only)

Users can dynamically select the model and run OCR inference directly in the browser.

------------------------------------------------------------------------

## 📌 Future Improvements

1.  Implement attention-based OCR models.
2.  Integrate TensorBoard for better training visualization.

------------------------------------------------------------------------