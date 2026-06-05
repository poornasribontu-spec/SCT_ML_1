from __future__ import annotations

import csv
from pathlib import Path


DATASET_PATHS = (
    Path("dataset/house_price.csv"),
    Path("dataset/house_price.csv.csv"),
    Path("dataset/house_prices.csv"),
    Path("dataset/house_prices.csv.csv"),
    Path("dataset/train.csv"),
    Path("dataset/train.csv.csv"),
    Path("house_price.csv"),
    Path("house_price.csv.csv"),
    Path("house_prices.csv"),
    Path("house_prices.csv.csv"),
    Path("train.csv"),
    Path("train.csv.csv"),
)

SAMPLE_DATA = [
    {"square_footage": 850, "bedrooms": 2, "bathrooms": 1, "price": 145000},
    {"square_footage": 1100, "bedrooms": 2, "bathrooms": 2, "price": 185000},
    {"square_footage": 1250, "bedrooms": 3, "bathrooms": 2, "price": 215000},
    {"square_footage": 1500, "bedrooms": 3, "bathrooms": 2, "price": 255000},
    {"square_footage": 1750, "bedrooms": 3, "bathrooms": 3, "price": 305000},
    {"square_footage": 2050, "bedrooms": 4, "bathrooms": 3, "price": 365000},
    {"square_footage": 2400, "bedrooms": 4, "bathrooms": 3, "price": 420000},
    {"square_footage": 2750, "bedrooms": 5, "bathrooms": 4, "price": 505000},
]


def find_dataset() -> Path | None:
    for path in DATASET_PATHS:
        if path.exists():
            return path
    return None


def load_data() -> tuple[list[list[float]], list[float], str]:
    dataset_path = find_dataset()

    if dataset_path is None:
        x_values = [
            [row["square_footage"], row["bedrooms"], row["bathrooms"]]
            for row in SAMPLE_DATA
        ]
        y_values = [row["price"] for row in SAMPLE_DATA]
        return x_values, y_values, "sample data"

    x_values = []
    y_values = []

    with dataset_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"{dataset_path} is empty or does not contain a header row.")

        for row in reader:
            square_footage = (
                row.get("square_footage")
                or row.get("SquareFootage")
                or row.get("Square_Footage")
                or row.get("sqft")
                or row.get("sqft_living")
                or row.get("sqft_above")
                or row.get("area")
                or row.get("GrLivArea")
            )
            bedrooms = row.get("bedrooms") or row.get("Bedrooms") or row.get("BedroomAbvGr")
            bathrooms = row.get("bathrooms") or row.get("Bathrooms") or row.get("FullBath")
            price = row.get("price") or row.get("Price") or row.get("SalePrice")

            if not all((square_footage, bedrooms, bathrooms, price)):
                continue

            try:
                x_values.append(
                    [
                        float(str(square_footage).replace(",", "")),
                        float(str(bedrooms).replace(",", "")),
                        float(str(bathrooms).replace(",", "")),
                    ]
                )
                y_values.append(float(str(price).replace(",", "")))
            except ValueError:
                continue

    if len(x_values) < 5:
        headers = ", ".join(reader.fieldnames or [])
        raise ValueError(
            "Dataset must contain at least 5 valid rows with columns for square footage, "
            f"bedrooms, bathrooms, and price. Found columns: {headers}"
        )

    return x_values, y_values, str(dataset_path)


def solve_linear_equations(matrix: list[list[float]], values: list[float]) -> list[float]:
    size = len(values)
    augmented = [row[:] + [values[index]] for index, row in enumerate(matrix)]

    for pivot_index in range(size):
        best_row = max(range(pivot_index, size), key=lambda row: abs(augmented[row][pivot_index]))
        augmented[pivot_index], augmented[best_row] = augmented[best_row], augmented[pivot_index]

        pivot = augmented[pivot_index][pivot_index]
        if abs(pivot) < 1e-12:
            raise ValueError("Cannot train model because the input data is not varied enough.")

        augmented[pivot_index] = [value / pivot for value in augmented[pivot_index]]

        for row_index in range(size):
            if row_index == pivot_index:
                continue

            factor = augmented[row_index][pivot_index]
            augmented[row_index] = [
                value - factor * augmented[pivot_index][column_index]
                for column_index, value in enumerate(augmented[row_index])
            ]

    return [row[-1] for row in augmented]


def train_linear_regression(x_values: list[list[float]], y_values: list[float]) -> list[float]:
    x_with_intercept = [[1.0, *row] for row in x_values]
    column_count = len(x_with_intercept[0])

    xtx = [[0.0] * column_count for _ in range(column_count)]
    xty = [0.0] * column_count

    for row, price in zip(x_with_intercept, y_values):
        for i in range(column_count):
            xty[i] += row[i] * price
            for j in range(column_count):
                xtx[i][j] += row[i] * row[j]

    return solve_linear_equations(xtx, xty)


def predict_price(model: list[float], square_footage: float, bedrooms: float, bathrooms: float) -> float:
    intercept, sqft_weight, bedroom_weight, bathroom_weight = model
    return (
        intercept
        + sqft_weight * square_footage
        + bedroom_weight * bedrooms
        + bathroom_weight * bathrooms
    )


def mean_absolute_error(actual: list[float], predicted: list[float]) -> float:
    errors = [abs(actual_price - predicted_price) for actual_price, predicted_price in zip(actual, predicted)]
    return sum(errors) / len(errors)


def main() -> None:
    x_values, y_values, source = load_data()

    split_index = max(4, int(len(x_values) * 0.75))
    x_train = x_values[:split_index]
    y_train = y_values[:split_index]
    x_test = x_values[split_index:]
    y_test = y_values[split_index:]

    model = train_linear_regression(x_train, y_train)
    predictions = [predict_price(model, *features) for features in x_test]
    error = mean_absolute_error(y_test, predictions)

    sample_square_footage = 1800
    sample_bedrooms = 3
    sample_bathrooms = 2
    sample_prediction = predict_price(
        model,
        sample_square_footage,
        sample_bedrooms,
        sample_bathrooms,
    )

    print("Linear Regression House Price Prediction")
    print("----------------------------------------")
    print(f"Data source: {source}")
    print(f"Training rows: {len(x_train)}")
    print(f"Testing rows: {len(x_test)}")
    print()
    print("Model coefficients:")
    print(f"Intercept: {model[0]:,.2f}")
    print(f"Square footage coefficient: {model[1]:,.2f}")
    print(f"Bedrooms coefficient: {model[2]:,.2f}")
    print(f"Bathrooms coefficient: {model[3]:,.2f}")
    print()
    print(f"Mean absolute error: ${error:,.0f}")
    print()
    print("Sample prediction:")
    print(
        f"{sample_square_footage} sq ft, "
        f"{sample_bedrooms} bedrooms, "
        f"{sample_bathrooms} bathrooms -> ${sample_prediction:,.0f}"
    )


if __name__ == "__main__":
    main()
