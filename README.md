# Spam Message Classification

An SMS spam detection project with a simple Streamlit web app.

## Live app
The app is designed to run on Render. After deployment, add the public service URL here.

## Features
- Classifies an SMS as spam or not spam (ham)
- Shows model confidence
- Displays test-set accuracy
- Uses TF-IDF text features and Logistic Regression
- Downloads the public UCI SMS Spam Collection dataset when the app starts

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment on Render
- Runtime: Python
- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

## Model workflow
1. Load SMS messages and labels.
2. Clean message text.
3. Split into train and test sets using stratification.
4. Convert text to TF-IDF features.
5. Train Logistic Regression.
6. Evaluate on the held-out test set.
7. Predict spam/ham for the message entered in the app.

The dataset is downloaded from the UCI Machine Learning Repository at runtime, so the CSV does not need to be committed to this repository.
