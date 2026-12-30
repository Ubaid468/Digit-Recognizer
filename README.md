# Handwritten Digit Recognizer

Classifies handwritten digits (0-9) with scikit-learn. Compares four models by 5-fold cross-validation and saves the best.

## Run
    pip install -r requirements.txt
    python main.py train
    python main.py predict path/to/digit.png

Dataset: the 8x8 digits set bundled with scikit-learn (1,797 samples).
