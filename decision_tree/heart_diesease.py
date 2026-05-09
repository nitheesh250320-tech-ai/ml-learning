import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler    
from sklearn.model_selection import GridSearchCV,cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset

data = pd.read_csv(r'decision_tree\heart (1).csv')

pd.set_option('display.max_columns', None)

x = data.drop('target',axis=1)
y = data['target']

"""y.value_counts().plot(kind='bar')
plt.show()"""

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

pipeline =Pipeline([('imputer',SimpleImputer(strategy='median'))
                    ,('scalar',StandardScaler())
                    ,('model',DecisionTreeClassifier(random_state=42))])
parameters ={'model__criterion':['gini','entropy'],
             'model__max_depth':[3,5,7,10],
             'model__min_samples_split':[2,5,10]}
grid = GridSearchCV(estimator=pipeline,param_grid=parameters,cv=5,n_jobs=-1,verbose=2,scoring='accuracy')

grid.fit(x_train,y_train)
best_model = grid.best_estimator_

print("\nBest Parameters:")
print(grid.best_params_)

print("\nBest CV Score:")
print(grid.best_score_)

cv = cross_val_score(best_model,x_train,y_train,cv=5,scoring='accuracy')
print("\nCross Validation Scores:", cv)
print("\nMean Cross Validation Score:", cv.mean())

y_pred =best_model.predict(x_test)
print("\ntest accuracy:",accuracy_score(y_test,y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

cm=confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))   
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted') 
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

plt.figure(figsize=(8,5))

plt.plot(
    range(1, len(cv)+1),
    cv,
    marker='o'
)

plt.xlabel("Fold")
plt.ylabel("Accuracy")

plt.title("Cross Validation Scores")

plt.ylim(0.7, 1.0)

plt.grid(True)

plt.show()

plt.figure(figsize=(30, 15))
import sklearn.tree as tree
tree.plot_tree(
    best_model.named_steps['model'],
    
    feature_names=x.columns,
    
    class_names=['No Disease', 'Disease'],
    
    filled=True,
    
    rounded=True,
    
    fontsize=12,
    
    proportion=True,
    
    precision=2
)

plt.title("Decision Tree Visualization", fontsize=20)

plt.tight_layout()

plt.show()
