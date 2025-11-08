import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)


def clean_tweet(tweet: str) -> str:
    tweet = re.sub(r"http\S+|@\S+|#\S+", "", tweet)
    tweet = re.sub(r"[^A-Za-z\s]", "", tweet.lower())
    words = tweet.split()
    words = [word for word in words if word not in stopwords.words('english')]
    return " ".join(words)
