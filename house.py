import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("housing.csv")

y = df["price"]
X = df.drop("price", axis=1)

# Fix 1: Use pd.get_dummies on X instead of df.get_dummies
X = pd.get_dummies(X, drop_first=True)

# Fix 2: Unpack train sets first, then test sets (X_train, X_test, y_train, y_test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)
tree = RandomForestRegressor(random_state=42)
tree.fit(X_train, y_train)
tree_pred = tree.predict(X_test)
print(pred)
print("Mean Squared Error:", mean_squared_error(y_test, pred))
print("R^2 Score:", r2_score(y_test, pred))
print("Random Forest Predictions:", tree_pred)
print("Random Forest Mean Squared Error:", mean_squared_error(y_test, tree_pred))
print("Random Forest R^2 Score:", r2_score(y_test, tree_pred))
