from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error , mean_absolute_error , r2_score
import pandas as pd
import joblib

data=fetch_california_housing()
x=pd.DataFrame(data.data, columns=data.feature_names)
y=pd.Series(data.target, name='price')

print("total records", x.shape[0])
print("total features", x.shape[1])
print("target records", y.shape[0])

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

print("X_train shape", X_train.shape)
print("X_test shape", X_test.shape)
print("y_train shape", y_train.shape)
print("y_test shape", y_test.shape)

#train model
model=RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred=model.predict(X_test)
mae=mean_absolute_error(y_test,y_pred)
RScore=r2_score(y_test, y_pred)
print(f"average error:,${mae*100000:,.0f}")
print(f"R2 score: {RScore:.2f}")
joblib.dump(model, "House_model.joblib", compress=3)
joblib.dump(x.columns, "House_model_columns.joblib", compress=3)
