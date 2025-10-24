

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import warnings

warnings.filterwarnings("ignore")


data = pd.DataFrame({
    'Temperature': [22, 25, 30, 28, 35, 40, 38, 26, 32, 29],
    'Humidity': [80, 75, 60, 65, 50, 40, 45, 70, 55, 68],
    'Soil Moisture': [70, 65, 40, 45, 30, 20, 25, 60, 35, 50],
    'Water_Needed': ['No', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No']
})


plt.figure(figsize=(6,4))
sns.scatterplot(x='Temperature', y='Soil Moisture', hue='Water_Needed', data=data, s=100)
plt.title('Temperature vs Soil Moisture (Water Need)')
plt.xlabel('Temperature (°C)')
plt.ylabel('Soil Moisture (%)')
plt.grid(True)
plt.show()


data['Water_Needed'] = data['Water_Needed'].map({'Yes': 1, 'No': 0})
X = data[['Temperature', 'Humidity', 'Soil Moisture']]
y = data['Water_Needed']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(" Model Accuracy:", round(accuracy, 2))


cm = confusion_matrix(y_test, y_pred, labels=[0,1])
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap='Greens', xticklabels=['No','Yes'], yticklabels=['No','Yes'])
plt.title('Confusion Matrix - Smart Irrigation Predictor')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

print("\n Predicting Water Requirement for Your Input:")
temp = float(input("Enter Temperature (°C): "))
humidity = float(input("Enter Humidity (%): "))
soil = float(input("Enter Soil Moisture (%): "))

user_input = pd.DataFrame([[temp, humidity, soil]], 
                          columns=['Temperature','Humidity','Soil Moisture'])

prediction = model.predict(user_input)[0]

print("\n Result: Plant needs water? →", "Yes" if prediction == 1 else "No ")

plt.figure(figsize=(6,4))
sns.barplot(x=['Temperature','Humidity','Soil Moisture'], 
            y=[temp, humidity, soil], 
            palette='coolwarm', legend=False)
plt.title('Current Environmental Conditions')
plt.ylabel('Value')
plt.show()
