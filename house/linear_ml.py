import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split    
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer   
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
train_data = pd.read_csv(r'house\train (1).csv')
test_data = pd.read_csv(r'house\test.csv')
#print(train_data.head().T)



pd.set_option('display.max_columns', None)  # Show all columns in the output
pd.set_option('display.width', None)  # Adjust the width of the display to fit all columns  
pd.set_option('display.max_rows', None)  # Show all rows in the output

"""
print(train_data.head().T)
print('\n-----------------------------')"""
"""
#print(test_data.head())

# Check for missing values"""
#print(train_data.isnull().sum())
"""missing = train_data.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)

print(missing)"""

x = train_data.drop(['SalePrice'], axis=1)
y=train_data['SalePrice']

num_cols = x.select_dtypes(include=["int64",'float64']).columns
cat_cols = x.select_dtypes(include=["object"]).columns

"""print(num_cols)
print(cat_cols)"""
"""print("Numerical Columns:")
for i, col in enumerate(num_cols, 1):
    print(f"{i}. {col}")

print("\nCategorical Columns:")
for i, col in enumerate(cat_cols, 1):
    print(f"{i}. {col}")"""
missing = train_data.isnull().sum()
missing_pct = (missing/len(train_data))*100
missing_df = pd.DataFrame({"count":missing,"percent":missing_pct}).query("count>0").sort_values("percent",ascending=False)
#print(missing_df.head(20))

drop_cols = ["PoolQC","MiscFeature","Alley","Fence"]
x = train_data.drop(columns=drop_cols+['SalePrice'])
y = train_data['SalePrice']

test_x = test_data.drop(columns=[c for c in drop_cols if c in test_data.columns])
#Sprint(train_data.head().T)

zero_fill = ["GarageYrBlt","GarageArea","GarageCars","BsmtFinSF1","BsmtFinSF2","BsmtUnfSF","TotalBsmtSF","BsmtFullBath","BsmtHalfBath"]
for c in zero_fill:
    x[c] =x[c].fillna(0)
    if c in test_x.columns:
        test_x[c] = test_x[c].fillna(0)
none_fill = ["GarageType","GarageFinish","GarageQual","GarageCond",
    "BsmtQual","BsmtCond","BsmtExposure","BsmtFinType1","BsmtFinType2",
    "FireplaceQu"]  
for c in none_fill:
    x[c] =x[c].fillna("None")
    if c in test_x.columns:
        test_x[c] = test_x[c].fillna("None")      

if "LotFrontage" in x.columns:
    med = x["LotFrontage"].median()
    x["LotFrontage"] = x["LotFrontage"].fillna(med)
    if "LotFrontage" in test_x.columns:
        test_x["LotFrontage"] = test_x["LotFrontage"].fillna(med)

x = x.drop(columns=["Id"],errors="ignore")
test_ids = test_x["Id"] if "Id" in test_x.columns else None
test_x = test_x.drop(columns=["Id"],errors="ignore")
num_cols = x.select_dtypes(include=["int64", "float64"]).columns
cat_cols = x.select_dtypes(include=["object"]).columns

num_pipeline = Pipeline([( "imputer", SimpleImputer(strategy="median")),
                         ("scaler",StandardScaler())])
cat_pipeline = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("encoder", OneHotEncoder(handle_unknown="ignore"))])

preprocessor = ColumnTransformer([("num", num_pipeline, num_cols),
                                ("cat", cat_pipeline, cat_cols)])

model = Pipeline([("prep",preprocessor),("lr",LinearRegression())])

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

model.fit(x_train,y_train)
pred = model.predict(x_test)
print("Model trained successfully")

print("Mean Squared Error:", mean_squared_error(y_test, pred))
print("R^2 Score:", r2_score(y_test, pred))

import matplotlib.pyplot as plt
import numpy as np

# ---------- 1. Actual vs Predicted ----------
plt.figure()
plt.scatter(y_test, pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted")

# reference line (perfect prediction)
min_val = min(y_test.min(), pred.min())
max_val = max(y_test.max(), pred.max())
plt.plot([min_val, max_val], [min_val, max_val])

plt.show()


# ---------- 2. Residual Plot ----------
residuals = y_test - pred

plt.figure()
plt.scatter(pred, residuals)
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.axhline(y=0)
plt.show()


# ---------- 3. Error Distribution ----------
plt.figure()
plt.hist(residuals, bins=30)
plt.xlabel("Residuals")
plt.title("Residual Distribution")
plt.show()
