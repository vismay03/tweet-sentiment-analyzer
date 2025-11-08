# Tweet Sentiment Analyzer

A beginner-friendly NLP project that predicts whether a tweet is **positive** or **negative** using Machine Learning.

## Features

- Cleans and preprocesses tweet text
- Uses TF-IDF + Logistic Regression
- Achieves ~70% accuracy on test data
- Simple Streamlit app for real-time analysis

## 🗂 Folder Structure

```text
tweet-sentiment/
│
├── data/
│   └── tweet.csv
│
├── src/
│   ├── preprocess.py
│   ├── train_model.py
│   ├── app.py
│
├── requirements.txt
└── README.md
```

## 📦 Dataset

Download the dataset from [Kaggle - Sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140)  
Place it in the `data/` folder before running the notebook or script.


## How to Run

```bash
pip install -r requirements.txt
cd src
python train_model.py
streamlit run app.py
```
