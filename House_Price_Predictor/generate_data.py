import pandas as pd
import random
import os

os.makedirs("data", exist_ok=True)

data = []

for _ in range(1000):

    area = random.randint(500, 5000)

    rooms = random.randint(1, 6)

    location_score = random.randint(1, 10)

    house_age = random.randint(1, 30)

    parking = random.randint(0, 3)

    price = (
        area * 20
        +
        rooms * 100000
        +
        location_score * 50000
        -
        house_age * 10000
        +
        parking * 50000
    )

    data.append([
        area,
        rooms,
        location_score,
        house_age,
        parking,
        price
    ])

df = pd.DataFrame(
    data,
    columns=[
        "area",
        "rooms",
        "location_score",
        "house_age",
        "parking",
        "price"
    ]
)

df.to_csv(
    "data/house_price_data.csv",
    index=False
)

print("Dataset Created")