# Spam Email Classifier

## Overview
This project is a Natural Language Processing (NLP) machine learning pipeline designed to detect spam messages. Built with Python and Scikit-learn, it processes raw text data and classifies it as either "Spam" or "Ham" (normal). The project emphasizes model evaluation and optimization, showcasing the transition from a baseline model to a fine-tuned classifier.

## Features
- **Text Preprocessing:** Automated tokenization, punctuation removal, and stopword filtering using NLTK.
- **Feature Extraction:** TF-IDF (Term Frequency-Inverse Document Frequency) vectorization to convert text into meaningful numerical features.
- **Model Training & Tuning:** Implements a Multinomial Naive Bayes classifier and uses `GridSearchCV` to optimize hyperparameters (like alpha smoothing and n-gram ranges).
- **Performance Visualization:** Includes a comparative analysis of the baseline vs. optimized models.
- **Interactive Interface:** A simple built-in function to test custom messages on the fly.

## Dataset
The model is trained on the widely used **SMS Spam Collection Dataset**. The script automatically fetches the raw CSV data from a public repository, making setup seamless.

## Results & Performance
Hyperparameter tuning significantly improved the model's ability to catch actual spam (Recall) while maintaining high overall accuracy. 

**Optimized Model Metrics:**
- **Accuracy:** 98.2%
- **Precision:** 98.5%
- **Recall:** 88.0% *(A significant improvement from the 76.0% baseline)*
- **F1-Score:** 93.0%

*(See the generated bar chart in the project for the full visual comparison).*

## Getting Started

### Prerequisites
Ensure you have the following libraries installed in your Python environment. Since this is designed to be run in Jupyter Lab, you can install missing packages using `%pip install`:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk
```

### Running the Project in Jupyter Lab
1. Open your Jupyter Lab environment.
2. Copy the provided Python script blocks into sequential cells.
3. Run the cells in order to:
   - Download and preprocess the dataset.
   - Train and evaluate the baseline Naive Bayes model.
   - Run the Grid Search optimizer to find the best parameters.
   - Generate a Seaborn bar plot comparing the models.
4. In the final cell, use the custom interface to test your own inputs, e.g., `check_spam("Congratulations, you won a free ticket!")`.

## Learning Outcomes
This project serves as a practical exploration of NLP fundamentals, text classification, model evaluation metrics (Accuracy, Precision, Recall, F1-Score), and the importance of hyperparameter tuning in building reliable machine learning systems.
