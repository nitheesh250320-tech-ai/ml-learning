import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (StandardScaler,PolynomialFeatures,OneHotEncoder)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score,mean_squared_error
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score,GridSearchCV



data = pd.read_csv(
    r'poly_l1_l2/Cars Datasets 2025.csv',encoding='latin1')

#print(data.head(10).T)

"""Company Names', 'Cars Names', 'Engines', 'CC/Battery Capacity',
       'HorsePower', 'Total Speed', 'Performance(0 - 100 )KM/H', 'Cars Prices',
       'Fuel Types', 'Seats', 'Torque"""

data['CC/Battery Capacity'] = (data['CC/Battery Capacity'].str.replace(",","",regex=False).str.extract(r"(\d+)").astype(float))
data['HorsePower'] = (data['HorsePower'].str.extract(r"(\d+)").astype(float))
data['Total Speed']=(data['Total Speed'].str.extract(r"(\d+)").astype(float))
data['Performance(0 - 100 )KM/H']=(data['Performance(0 - 100 )KM/H'].str.extract(r"([\d.]+)").astype(float))
data['Torque']=(data['Torque'].str.extract(r"(\d+)").astype(float))
data['Cars Prices'] = (
    data['Cars Prices']
    .str.replace("$","",regex=False)
    .str.replace(",","",regex=False)
    .str.extract(r"([\d.]+)")
    .astype(float)
)

data.dropna(inplace=True)


text_col = 'Cars Names'

x_no_text = data.drop(columns = ['Cars Prices',text_col])

num_col = x_no_text.select_dtypes(include=np.number).columns
cat_col = x_no_text.select_dtypes(include='object').columns

"""for i,num in enumerate(num_col):
 print(f"{i}:{num}")


for i,cat in enumerate(cat_col):
 print(f"{i}:{cat}") """

#print(x.isnull().sum())
num_pipe = Pipeline([("poly",PolynomialFeatures(degree=2)),
                     ("scalar",StandardScaler())])
cat_pipe = Pipeline([("encoder",OneHotEncoder(handle_unknown="ignore"))])

preprocessor = ColumnTransformer([("num",num_pipe,num_col),
                                  ("cat",cat_pipe,cat_col),
                                  ("text",TfidfVectorizer(),text_col)])
model_pipline = Pipeline([("preprocessor",preprocessor),("model",ElasticNet(max_iter=10000))])

x = data.drop('Cars Prices',axis = 1)
y = np.log1p(data['Cars Prices'])

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.1,random_state=42)
"""score = cross_val_score(model_pipline,x,y,cv=5,scoring='r2',n_jobs=-1)
print("\nCross Validation Scores:")
print(score)
print("\nAverage CV R2:")

print(score.mean())"""
param_grid = {"model__alpha":[0.00001,0.001,0.01,0.1,50,100],
              "model__l1_ratio":[0.2,0.5,0.8]
              ,"preprocessor__num__poly__degree":[1,2]}

grid = GridSearchCV(estimator=model_pipline,param_grid=param_grid,cv=5,scoring='r2',n_jobs=-1)
grid.fit(x,y)

print("Best Parameters:")
print(grid.best_params_)

print("\nBest CV Score:")
print(grid.best_score_)

best_model = grid.best_estimator_
best_model.fit(x_train,y_train)
y_pred = best_model.predict(x_test)
print("R2 Score:")
print(r2_score(y_test,y_pred))
print("\nMSE:")
print(mean_squared_error(y_test, y_pred))

plt.figure(figsize = [4,6])
plt.scatter(y_test,y_pred,alpha=0.6)
plt.plot([y_test.min(),y_test.max()],
         [y_test.min(),y_test.max()],'r--')
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted Prices")

plt.show()







