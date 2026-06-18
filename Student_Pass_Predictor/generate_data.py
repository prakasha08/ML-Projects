import pandas as pd
import random

data = []

for _ in range(500):

    study_hours = random.randint(1, 10)
    attendance = random.randint(40, 100)
    assignment_score = random.randint(30, 100)

    total = (
        study_hours * 5 +
        attendance * 0.3 +
        assignment_score * 0.4
    )

    result = "Pass" if total > 55 else "Fail"

    data.append([
        study_hours,
        attendance,
        assignment_score,
        result
    ])

df = pd.DataFrame(
    data,
    columns=[
        "study_hours",
        "attendance",
        "assignment_score",
        "result"
    ]
)

df.to_csv("data/student_pass_data.csv", index=False)

print("Dataset Created")

import os

print(os.getcwd())