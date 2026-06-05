import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
data = {
    'Square_Feet': [1000, 1500, 1800, 2400, 3000, 3500, 4000],
    'Bedrooms': [2, 3, 3, 4, 4, 5, 5],
    'Bathrooms': [1, 2, 2, 3, 3, 4, 4],
    'Price': [200000, 300000, 360000, 450000, 500000, 650000, 700000]
}
df = pd.DataFrame(data)
X = df[['Square_Feet', 'Bedrooms', 'Bathrooms']]
y = df['Price']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Predicted Prices:")
for pred in predictions:
    print(pred)
new_house = [[2500, 4, 3]]  # Square_Feet, Bedrooms, Bathrooms
predicted_price = model.predict(new_house)
print("\nPredicted price for new house:", predicted_price[0])