# Radar Signal Classification Enhanced V2: Complete Vector Analysis with Daubechies 1

## Overview
This project implements an advanced radar signal classification system using deep learning techniques. It combines multiple signal processing approaches including spectrograms, Daubechies wavelets, and frequency domain analysis to achieve high classification accuracy for various radar signal types.

## Features
- Multi-feature signal processing:
  - Spectrogram analysis
  - Daubechies wavelet decomposition (level 3)
  - FFT-based frequency analysis
- Deep learning model with anti-overfitting measures
- Support for AM signal combination
- Cross-validation capability
- Comprehensive visualization tools
- Detailed logging and metrics tracking

## Project Structure
```
.
├── src/
│   ├── data_loader.py      # Data loading and preprocessing
│   ├── model.py           # Neural network model definition
│   ├── train.py           # Training and evaluation logic
│   └── utils.py           # Visualization and utility functions
├── results/
│   ├── models/            # Saved model checkpoints
│   ├── plots/             # Generated visualizations
│   └── logs/              # Training logs and metrics
├── main.py                # Main entry point
├── requirements.txt       # Project dependencies
└── logging.conf          # Logging configuration
```

## Signal Types
The system classifies the following radar signal types:
- AM_combined (AM-DSB, AM-SSB, ASK)
- BPSK_SATCOM
- FMCW_Radar Altimeter
- PULSED_Air-Ground-MTI
- PULSED_Airborne-detection
- PULSED_Airborne-range
- PULSED_Ground mapping

## Model Architecture
The neural network model consists of:
- Input layer (493 features)
- Dense layer (256 units) + BatchNorm + Dropout
- Dense layer (128 units) + BatchNorm + Dropout
- Output layer (7 units, softmax activation)

## Performance
- Overall accuracy: 98.04%
- AM signals accuracy: 96.01%
- AM signals recall: 96.01%

## Data Split
- Training: 70%
- Validation: 15%
- Testing: 15%

## Requirements
```
numpy
tensorflow
scipy
pywt
h5py
scikit-learn
matplotlib
seaborn
tqdm
```

## Usage
1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run training:
```bash
python main.py --train_dataset path/to/train.hdf5 --test_dataset path/to/test.hdf5
```

### Command Line Arguments
- `--train_dataset`: Path to training HDF5 dataset (required)
- `--test_dataset`: Path to testing HDF5 dataset (optional)
- `--data_percentage`: Percentage of data to use (default: 1.0)
- `--samples_per_class`: Number of samples per class (default: 25)
- `--model_type`: Model type ('tf' or 'rf', default: 'tf')
- `--epochs`: Number of training epochs (default: 50)
- `--batch_size`: Training batch size (default: 32)
- `--cross_validation`: Enable cross-validation
- `--cv_splits`: Number of cross-validation splits (default: 5)
- `--combine_am`: Combine AM-related signals
- `--no_class_weights`: Disable class weights
- `--no_early_stopping`: Disable early stopping

## Signal Processing
Each signal is processed through:
1. Normalization
2. Spectrogram generation (nperseg=64, noverlap=32)
3. Daubechies wavelet decomposition (level 3)
4. FFT analysis with statistical features

## Results
The model achieves high accuracy across all signal types, with particular attention to:
- AM signal classification
- PULSED signal differentiation
- Cross-type signal discrimination

## Contributing
Feel free to submit issues and enhancement requests.

## License
This project is licensed under the MIT License.
