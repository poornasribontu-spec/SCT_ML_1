# House Price Prediction

Run the project with:

```powershell
python house_price.py
```

The script prints the data source, model equation, evaluation metrics, and a sample prediction.

If no CSV dataset is found, it uses built-in sample data so output is still displayed. To use your own data, add one of these files:

- `dataset/train.csv`
- `dataset/house_prices.csv`
- `dataset/house_price.csv`
- `train.csv`
- `house_prices.csv`
- `house_price.csv`

Supported feature columns include:

- `area`, `bedrooms`, `bathrooms`
- `GrLivArea`, `BedroomAbvGr`, `FullBath`
- `sqft_living`, `bedrooms`, `bathrooms`

Supported target columns include `price`, `Price`, `SalePrice`, or `target`.
