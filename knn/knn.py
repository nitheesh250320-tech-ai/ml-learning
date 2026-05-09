import pandas as pd
import numpy as np  
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score     
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score,GridSearchCV
from imblearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score,roc_curve

df = pd.read_csv(r'knn\adult.csv')

pd.set_option('display.max_columns', None)
df.replace('?',np.nan,inplace=True)
#print(df.head(12).T)
df.dropna(inplace=True)

"""print(df.shape)

print(df.columns)
"""
#df.info()


#print(df.head(15).T)
target = 'income'
x = df.drop([target],axis=1)
y = df[target]

#y =y.apply(lambda x: 1 if x == '>50K' in str(x) else 0)
y = y.str.strip().map({'>50K': 1, '<=50K': 0})

"""plt.figure(figsize=(6,4))
y.value_counts().plot(kind='bar')
plt.title('class Distribution')
plt.xlabel('Income class')
plt.ylabel('count')
plt.xticks([0,1],['<=50k','>50k'],rotation = 0)
plt.show()"""

num_col = x.select_dtypes(include=[np.int64, np.float64]).columns
cat_col = x.select_dtypes(include=[object]).columns


x = pd.get_dummies(x,columns=cat_col,drop_first=True)

skew_values = x[num_col].skew()
skewed = skew_values[abs(skew_values)>1].index
"""print("Highly Skewed Columns:\n")
print(skewed)"""

x[skewed]=np.log1p(x[skewed])
#print(x[skewed].skew())

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)

pipeline = Pipeline([('smote',SMOTE(random_state=42)),
                     ('scaler',StandardScaler()),
                     ('knn',KNeighborsClassifier(n_neighbors=12,weights='distance'))])

param_grid = {'knn__n_neighbors':[5,7,9,11,13],
              'knn__weights':['uniform','distance']}

grid_search = GridSearchCV(estimator=pipeline,param_grid=param_grid,cv=5,scoring='f1',
                           n_jobs=-1,verbose=2)
lr_pipeline = Pipeline(steps=[
    ('smote', SMOTE(random_state=42)),
    ('scaler', StandardScaler()),
    ('lr', LogisticRegression(max_iter=2000, random_state=42))
])
lr_param_grid = [
    {
        'lr__C': [0.01, 0.1, 1,10],
        'lr__penalty': ['l1'],
        'lr__solver': ['liblinear']
    },
    {
        'lr__C': [0.01, 0.1, 1,10],
        'lr__penalty': ['l2'],
        'lr__solver': ['liblinear', 'lbfgs']
    }
]
lr_grid = GridSearchCV(estimator=lr_pipeline,param_grid=lr_param_grid,cv=5,scoring='f1',n_jobs=-1,
                       verbose=2)

print("\n========== KNN ==========")

cv_score = cross_val_score(pipeline,x_train,y_train,cv=5,scoring='f1')
print("\nCross-Validation Scores:", cv_score)
print("\nAverage CV Score:", cv_score.mean())
    
print("\n========== LOGISTIC REGRESSION ==========")

lr_cv = cross_val_score(lr_pipeline,x_train,y_train,cv=5,scoring='f1')
print("\nCross-Validation Scores:", lr_cv)
print("\nAverage CV Score:", lr_cv.mean())

lr_grid.fit(x_train,y_train)
print("\nBest Parameters:", lr_grid.best_params_)
print("\nBest Cross-Validation Score:", lr_grid.best_score_)

lr_best_model = lr_grid.best_estimator_

lr_pred = lr_best_model.predict(x_test)

print("\n========== LOGISTIC REGRESSION TEST RESULTS ==========")

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, lr_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, lr_pred))

print("\nAccuracy Score:")
print(accuracy_score(y_test, lr_pred))

cm = confusion_matrix(y_test,lr_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues')
plt.title('Logistic Regression Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()
grid_search.fit(x_train,y_train)
print("\nBest Parameters:", grid_search.best_params_)
print("\nBest Cross-Validation Score:", grid_search.best_score_)

best_model = grid_search.best_estimator_

y_pred = best_model.predict(x_test)
print("Confusion Matrix:\n",confusion_matrix(y_test,y_pred))
print("\nClassification Report:\n",classification_report(y_test,y_pred))    
print("\nAccuracy Score:",accuracy_score(y_test,y_pred))

kcm=confusion_matrix(y_test,y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(kcm,annot=True,fmt='d',cmap='Blues')
plt.title('KNN Confusion Matrix')   
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

models = ['KNN','Logistic Regression']

accuracies = [accuracy_score(y_test,y_pred),accuracy_score(y_test,lr_pred)] 
plt.figure(figsize=(6,4))
plt.bar(models,accuracies,color=['blue','orange'])
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy')
plt.xlabel('Model')
plt.ylim(0.7,1.0)
plt.show()

knn_probs = best_model.predict_proba(x_test)[:,1]
lr_probs = lr_best_model.predict_proba(x_test)[:,1] 
knn_fpr,knn_tpr,_ =roc_curve(y_test,knn_probs)
lr_fpr,lr_tpr,_ = roc_curve(y_test,lr_probs)
plt.figure(figsize=(7,6))

plt.plot(knn_fpr,knn_tpr,label='KNN')
plt.plot(lr_fpr,lr_tpr,label='Logistic Regression')
plt.plot([0,1],[0,1],linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel('true Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend()
plt.show()

