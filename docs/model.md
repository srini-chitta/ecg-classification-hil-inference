# Model Documentation

## Model Used: Random Forest Classifier

### Why Random Forest?
- **Robust to Overfitting**: Random Forests are ensemble models that average multiple decision trees, reducing the risk of overfitting compared to single trees.
- **Handles Mixed Features**: Works well with both simple image statistics and deep CNN features.
- **Feature Importance**: Provides a natural way to assess feature importance, enabling feature selection and model interpretability.
- **Nonlinear Relationships**: Can capture complex, nonlinear relationships in the data, which are common in ECG signals.
- **Efficient and Scalable**: Fast to train and predict, suitable for medium-sized datasets like this one.

### Model Configuration
- **Type**: Random Forest
- **n_estimators**: 100
- **random_state**: 42 (for reproducibility)
- **Feature Selection**: After initial training, only the most influential features are retained for retraining.

## Model Performance
- **Training Accuracy**: 1.000 (100%)
- **Test Accuracy**: Not available (test set is unlabelled; only predictions are provided)
- **Validation**: If a validation split is used, metrics such as precision, recall, and F1-score can be reported.

## Why Not Deep Learning End-to-End?
- The dataset size is moderate, and Random Forests are less prone to overfitting on small/medium datasets compared to deep neural networks.
- CNN features are extracted and used as input to the Random Forest, combining the strengths of both approaches.

## Summary
Random Forests provide a strong, interpretable baseline for ECG image classification, especially when combined with deep features. This approach is robust, easy to tune, and provides insight into which features drive predictions.
