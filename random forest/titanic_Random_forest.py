import pandas as pd
import numpy as np
from seaborn import xkcd_palette
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (train_test_split,cross_val_score,GridSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (StandardScaler,OneHotEncoder)
from sklearn.metrics import (accuracy_score,classification_report,confusion_matrix,r2_score)

data = pd.read_csv(r'random forest\Titanic-Dataset.csv')
pd.set_option("display.max_columns", None)
#pd.set_option("display.max_colwidth", None)
data['family_size'] = data['SibSp']+data['Parch']+1
data['isAlone'] = (data['family_size']==1).astype(int)
data['title'] = data['Name'].str.extract(r"([A-Za-z]+)\.",expand=False)

#print(data.head())
#data.info()
#print(data.isnull().sum())

x = data.drop(['Survived','PassengerId','Name','Ticket','Cabin','SibSp','Parch'],axis=1)
y=data['Survived']
num_col=x.select_dtypes(include=["int64","float64"]).columns
cat_col = x.select_dtypes(include=["object"]).columns

"""for i,col in enumerate(num_col):
    print(f"{i}:{col}")
for i,o_col in enumerate(cat_col):
    print(f"{i}:{o_col}")
"""
num_pipe = Pipeline([('imputer',SimpleImputer(strategy="median")),
                     ("scalar",StandardScaler())])
cat_pipe = Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                     ('encoder',OneHotEncoder(handle_unknown="ignore"))])
preprocessor = ColumnTransformer([("num",num_pipe,num_col),
                         ("cat",cat_pipe,cat_col)])

model_pipeline = Pipeline([("preprocessor",preprocessor),
                           ("model",RandomForestClassifier(n_estimators=300,max_depth=5,
                                                          min_samples_leaf=2,min_samples_split=5,
                                                          class_weight='balanced',random_state=3))])
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=3)
"""
param_grid = {"model__n_estimators":[100,300,500],
              "model__max_depth":[5,10],
              "model__min_samples_split":[2,5]}"""

"""Invalid parameter 'min_sample_split' for estimator RandomForestClassifier(max_depth=5). Valid parameters are: ['bootstrap', 'ccp_alpha', 'class_weight', 'criterion', 'max_depth', 'max_features', 'max_leaf_nodes', 'max_samples', 'min_impurity_decrease', 'min_samples_leaf', 'min_samples_split', 'min_weight_fraction_leaf', 'monotonic_cst', 'n_estimators', 'n_jobs', 'oob_score', 'random_state', 'verbose', 'warm_start']."""

"""grid = GridSearchCV(estimator=model_pipeline,param_grid=param_grid,cv=5,scoring="accuracy",n_jobs=-1)"""
cross = cross_val_score(model_pipeline,x_train,y_train,cv=5,scoring='accuracy')


model_pipeline.fit(x_train,y_train)



y_pred = model_pipeline.predict(x_test)


# Accuracy
print("Accuracy Score:")
print(accuracy_score(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Cross Validation Results
print("\nCross Validation Scores:")
print(cross)

print("\nAverage Accuracy:")
print(cross.mean())

print("\nStandard Deviation:")
print(cross.std())