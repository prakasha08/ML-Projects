import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression

df = pd.read_csv(
    "data/student_pass_data.csv"
)

df["result"] = df["result"].map(
    {
        "Fail": 0,
        "Pass": 1
    }
)

X = df[
    [
        "study_hours",
        "attendance",
        "assignment_score"
    ]
]

y = df["result"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression()    

model.fit(
    X_train,
    y_train
)

y_pred = model.predict(X_test)

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(
    y_test,
    y_pred
)

print(accuracy)

from sklearn.metrics import confusion_matrix

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)

from sklearn.metrics import classification_report

print(
    classification_report(
        y_test,
        y_pred
    )
)

from sklearn.model_selection import cross_val_score

scores = cross_val_score(
    model,
    X,
    y,
    cv=5
)

print(scores)

print(scores.mean())

import joblib

joblib.dump(
    model,
    "models/student_model.pkl"
)

model = joblib.load(
    "models/student_model.pkl"
)