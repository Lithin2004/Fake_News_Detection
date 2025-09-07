import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

true = pd.read_csv("True.csv", on_bad_lines='skip')
fake = pd.read_csv("Fake.csv", on_bad_lines='skip')



true["class"] = 1
fake["class"] = 0


data = pd.concat([true, fake], axis=0)
data = data.drop(["title", "subject", "date"], axis=1)
data = data.reset_index(drop=True)


def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower().strip()
    return re.sub(r'\s+', ' ', text)

data["text"] = data["text"].apply(clean_text)


x = data["text"]
y = data["class"]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)


vectorizer = TfidfVectorizer()
xv_train = vectorizer.fit_transform(x_train)
xv_test = vectorizer.transform(x_test)

# LR = LogisticRegression()
# LR.fit(xv_train, y_train)
# print("Logistic Regression Accuracy Score:", LR.score(xv_test, y_test))


# RF = RandomForestClassifier()
# RF.fit(xv_train, y_train)
# print("Random Forest Accuracy Score:", RF.score(xv_test, y_test))

# GB = GradientBoostingClassifier()
# GB.fit(xv_train, y_train)
# print("Gradient Boosting Accuracy Score:", GB.score(xv_test, y_test))

DT = DecisionTreeClassifier()
DT.fit(xv_train, y_train)
print("Fake News Detection Accuracy Score:", DT.score(xv_test, y_test))
print(" Classification Report : ",classification_report(y_test, DT.predict(xv_test)))


# voting = VotingClassifier(estimators=[
#     ('lr', LR),
#     ('rf', RF),
#     ('dt', DT),
#     ('gb', GB)
# ], voting='hard')
# voting.fit(xv_train, y_train)
# pred_voting = voting.predict(xv_test)
# print("Fake News Detection Accuracy Score:", accuracy_score(y_test, pred_voting))
# print("Classification Report:\n", classification_report(y_test, pred_voting))



# === Manual Testing ===
def output(n):
    return "Fake News" if n == 0 else "Not a Fake News"

def manual_testing(news):
    testing_news = {"text": [news]}
    test_df = pd.DataFrame(testing_news)
    test_df["text"] = test_df["text"].apply(clean_text)
    test_xv = vectorizer.transform(test_df["text"])
    pred = DT.predict(test_xv)
    print("\nPrediction: {}".format(output(pred[0])))

# === Input Loop ===
while True:
    news = input("\nEnter the news you want to check (or type 'exit' to quit): ")
    if news.lower() == "exit":
        print("Exiting...")
        break
    manual_testing(news)


