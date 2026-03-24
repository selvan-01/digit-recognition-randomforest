# ============================================================
# 🧠 Digit Recognition using Random Forest Classifier
# ============================================================

# -----------------------------
# 📦 Import Required Libraries
# -----------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# 📁 Mount Google Drive (Colab)
# -----------------------------
from google.colab import drive
drive.mount('/content/gdrive')

# -----------------------------
# 📊 Load Dataset
# -----------------------------
file_path = "digit.csv"
dataset = pd.read_csv(file_path)

# -----------------------------
# 🔍 Explore Dataset
# -----------------------------
print("Dataset Shape:", dataset.shape)
print("\nFirst 5 Rows:\n", dataset.head())

# -----------------------------
# 🎯 Split Features (X) & Target (Y)
# -----------------------------
# First column = Label (digit)
# Remaining columns = Pixel values

X = dataset.iloc[:, 1:]   # Features (pixels)
Y = dataset.iloc[:, 0]    # Target (digit label)

print("\nFeature Shape:", X.shape)
print("Target Shape:", Y.shape)

# -----------------------------
# ✂️ Train-Test Split
# -----------------------------
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, Y, 
    test_size=0.25, 
    random_state=0
)

# -----------------------------
# 🤖 Model Training (Random Forest)
# -----------------------------
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()
model.fit(X_train, y_train)

# -----------------------------
# 🔮 Predictions
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# 📈 Model Evaluation
# -----------------------------
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy: {accuracy * 100:.2f}%")

# -----------------------------
# 🖼️ Visualize Prediction
# -----------------------------
index = 10  # Change index to view different samples

predicted_value = model.predict([X_test.iloc[index]])[0]
actual_value = y_test.iloc[index]

print(f"\n🔢 Predicted Digit: {predicted_value}")
print(f"🎯 Actual Digit: {actual_value}")

# Display image
plt.imshow(X_test.iloc[index].values.reshape(28, 28), cmap='gray')
plt.title(f"Predicted: {predicted_value}")
plt.axis('off')
plt.show()