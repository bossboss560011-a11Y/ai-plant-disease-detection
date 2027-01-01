# AI-Based Plant Leaf Disease Detection Using Deep Learning

**B.Tech Final Year Major Project**

## Abstract

LeafAI is an AI-assisted plant disease detection system that analyzes leaf images
and classifies them into healthy or disease categories. The project combines
transfer learning with MobileNetV2, TensorFlow/Keras training, image quality
validation, confidence reporting, batch screening, and a Streamlit dashboard.

## Technology stack

- Python
- TensorFlow/Keras
- MobileNetV2 transfer learning
- NumPy, Pandas, and Matplotlib
- OpenCV and Pillow
- Scikit-learn
- Streamlit

## Major-project features

- Transfer learning using ImageNet-pretrained MobileNetV2
- Data augmentation and validation-based checkpoint selection
- Single-image diagnosis with class probabilities
- Batch image screening with CSV export
- Image resolution, brightness, and sharpness checks
- Training metrics, confusion matrix, and classification report
- Session analysis history and downloadable JSON results
- Responsive dashboard and documented system limitations

## System workflow

Dataset -> preprocessing/augmentation -> MobileNetV2 transfer learning ->
evaluation -> Streamlit prediction -> guidance and result export.

## Project structure

```text
app/        Streamlit application
dataset/    Training, validation, and test images
models/     Trained model and class labels
report/     Project report and presentation
results/    Evaluation metrics and visualizations
src/        Training, evaluation, and dataset utilities
```

## Important
The project does NOT include fabricated model accuracy or a fake trained model. You must train the model on your selected labeled plant-leaf dataset before final submission.

## Setup
1. Install Python 3.11.x.
2. Create and activate a virtual environment.
3. Run `pip install -r requirements.txt`.
4. Generate the demo dataset (or replace it with your own labeled images):
   `python src/generate_demo_dataset.py`
5. Put labeled images in:
   `dataset/train/<class>/`
   `dataset/validation/<class>/`
   `dataset/test/<class>/`
6. Run:
   `python src/train.py`
7. Evaluate:
   `python src/evaluate.py`
8. Start the app:
   `streamlit run app/app.py`

## Application features
- Professional responsive Streamlit dashboard
- Single-image diagnosis with top-class probabilities
- Batch screening with CSV export
- Image resolution, brightness, and sharpness checks
- Session analysis history
- Disease guidance and safety disclaimer
- Model accuracy, loss, confusion matrix, and classification report
- MobileNetV2-compatible image preprocessing

## Final evidence to collect
- training/validation accuracy and loss plots
- confusion matrix
- classification report
- test results
- screenshots of the Streamlit app
- actual dataset details
- actual final metrics

## Disclaimer
The system is an academic prototype for image classification and should not be presented as a replacement for expert diagnosis.
