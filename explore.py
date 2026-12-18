from sklearn.datasets import fetch_california_housing
import pandas as pd
data=fetch_california_housing()
df=pd.DataFrame(data.data, columns=data.feature_names)
df['price']=data.target
print("shape", df.shape)
print("columns", df.columns)
print("head", df.head())
print("describe", df.describe())
print("info", df.info())
print("columns types", df.dtypes)
print("missing values", df.isnull().sum())
print("correlation", df.corr())
print("unique values", df.nunique())
