# RCA-Car-Price-Classification
Car Price Classification using Machine Learning
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from google.colab import files
uploaded = files.upload()

df = pd.read_csv(next(iter(uploaded)))
print(df.head())

df = df.dropna()

print(df.shape)
print(df.info())

df['Price_Category'] = pd.qcut(
    df['Price'],
    q=3,
    labels=['Low', 'Medium', 'High']
)

df = pd.get_dummies(df, drop_first=True)

X = df.drop('Price_Category_Low', axis=1, errors='ignore')

X = df.drop(columns=['Price_Category_Medium',
                     'Price_Category_High'], errors='ignore')

y = df['Price_Category']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred)*100)

print(classification_report(y_test, y_pred))

import seaborn as sns

sns.heatmap(confusion_matrix(y_test, y_pred),
            annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.show()

