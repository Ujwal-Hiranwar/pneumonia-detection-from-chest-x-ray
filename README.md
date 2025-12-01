# Pneumonia Detection from Chest X-Rays

This project provides a comprehensive pipeline for detecting pneumonia from chest X-ray images. It includes data preprocessing, training of classification and object detection models, evaluation, and prediction.

## Project Structure

```
├───config.yaml
├───main_evaluation.py
├───main_preprocessing.py
├───main_training.py
├───predict.py
├───requirements.txt
├───data/
│   ├───raw/
│   └───processed/
├───models/
│   ├───densenet121/
│   └───yolov8_pneumonia_detection/
├───outputs/
│   ├───logs/
│   └───visualizations/
└───src/
    ├───...
```

- **`config.yaml`**: Main configuration file for the project.
- **`main_preprocessing.py`**: Script for data preprocessing.
- **`main_training.py`**: Script for training the models.
- **`main_evaluation.py`**: Script for evaluating the models.
- **`predict.py`**: Script for making predictions on a single image.
- **`requirements.txt`**: Python dependencies.
- **`data/`**: Directory for raw and processed data.
- **`models/`**: Directory to save trained models.
- **`outputs/`**: Directory for logs, visualizations, and predictions.
- **`src/`**: Source code for the project.

## Setup

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd pneumonia-detection
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    **Note:** This is a crucial step. Make sure all dependencies are installed without errors before proceeding.

## Usage

### Phase 1: Data Preprocessing

Place your raw images in `data/raw/normal` and `data/raw/pneumonia`. Then, run the preprocessing script:

```bash
python main_preprocessing.py
```

This will process the images and save them in `data/processed`.

### Phase 2: Model Training

Run the training script. You will be prompted to choose which model to train.

```bash
python main_training.py
```

You will see the following prompt:

```
Select training mode:
  1. Train Classification Model (DenseNet121)
  2. Train Localization Model (YOLOv8)
  3. Train Both Models

Enter choice (1/2/3):
```

Enter your choice and press Enter. The trained models will be saved in the `models/` directory.

### Phase 3: Evaluation

To evaluate the trained models, run the evaluation script:

```bash
python main_evaluation.py
```

This will print evaluation metrics and save visualizations in the `outputs/visualizations` directory.

### Prediction

To make a prediction on a single image, use the `predict.py` script.

```bash
python predict.py --image /path/to/your/image.png --output_path /path/to/save/output.png
```

For example:

```bash
python predict.py --image normal.jpg --output_path predictions/normal_prediction.png
```

This will save a Grad-CAM visualization of the prediction.

## Configuration

The project can be configured by modifying the `config.yaml` file. This file contains settings for paths, data, models, and training parameters.