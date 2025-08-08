## SMS Spam Text Classifier (Neural Network)

An SMS spam filter built with a neural network, based on the freeCodeCamp challenge.

### Overview

Build a model that classifies SMS messages as **"ham"** (legitimate) or **"spam"** (advertisement). Use the SMS Spam Collection dataset and implement a `predict_message()` function that returns:

1. A probability between `0` (ham) and `1` (spam).
2. The label `"ham"` or `"spam"` based on the highest likelihood.
   ([Tai Le][1])

### Performance Note

Training time can be *very slow*. For a smoother experience, it's highly recommended to use this data pipeline optimization:

```python
train_dataset = train_dataset.shuffle(BUFFER_SIZE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
test_dataset = test_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
```

Skipping this step may prevent the model from fitting correctly.([Tai Le][1])

### Files & Structure

```
├── model.ipynb            # Jupyter notebook with data prep, model training, and evaluation
├── sms_spam_train.tsv     # Training data
├── sms_spam_test.tsv      # Test data
└── README.md              # This file
```

### How to Run

1. Load the SMS dataset.
2. Preprocess the text (e.g., vectorize or embed).
3. Build and train the neural model.
4. Define `predict_message(message: str) -> [probability, label]`.
5. Evaluate accuracy on test data.
