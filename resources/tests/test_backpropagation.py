
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


# Dataset XOR
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])


y = np.array([0, 1, 1, 0])


# Membuat model MLP
model = MLPClassifier(
    hidden_layer_sizes=(4,),
    activation='logistic',
    solver='adam',
    learning_rate_init=0.1,
    max_iter=10000,
    random_state=0
)


# Training
model.fit(X, y)


# Prediksi
predictions = model.predict(X)


# Probabilitas prediksi
probabilities = model.predict_proba(X)


# Evaluasi
accuracy = accuracy_score(y, predictions)


print("=== HASIL PELATIHAN MLP ===")


print("Jumlah neuron input:", X.shape[1])
print("Jumlah hidden layer:", len(model.hidden_layer_sizes))
print("Jumlah neuron hidden:", model.hidden_layer_sizes)
print("Jumlah neuron output:", model.n_outputs_)


print("\nBobot Input ke Hidden:")
print(model.coefs_[0])


print("\nBobot Hidden ke Output:")
print(model.coefs_[1])


print("\nBias Hidden:")
print(model.intercepts_[0])


print("\nBias Output:")
print(model.intercepts_[1])


print("\nJumlah iterasi:", model.n_iter_)
print("Loss terakhir:", model.loss_)
print("Akurasi:", accuracy * 100, "%")


print("\n=== HASIL PREDIKSI ===")


for i in range(len(X)):
    print(
        "Input:", X[i],
        "| Target:", y[i],
        "| Prediksi:", predictions[i],
        "| Probabilitas:", probabilities[i]
    )

print("")
print("================================")
print("================================")
print("")

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


# Memuat dataset Breast Cancer
data = load_breast_cancer()


X = data.data
y = data.target


print("Nama kelas:", data.target_names)
print("Jumlah data:", X.shape[0])
print("Jumlah fitur:", X.shape[1])


# Membagi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,test_size=0.2,random_state=42
)


# Membuat model MLP
model = MLPClassifier()


# Training
model.fit(X, y)


# Prediksi
predictions = model.predict(X)


# Probabilitas prediksi
probabilities = model.predict_proba(X)


# Evaluasi
accuracy = accuracy_score(y, predictions)
cm = confusion_matrix(y, predictions)


print("=== HASIL PELATIHAN MLP ===")


print("Jumlah data:", X.shape[0])
print("Jumlah neuron input:", X.shape[1])
print("Jumlah hidden layer:", len(model.hidden_layer_sizes))
print("Jumlah neuron hidden:", model.hidden_layer_sizes)
print("Jumlah neuron output:", model.n_outputs_)


print("\nBobot Input ke Hidden:")
print(model.coefs_[0])


print("\nBobot Hidden ke Output:")
print(model.coefs_[1])


print("\nBias Hidden:")
print(model.intercepts_[0])


print("\nBias Output:")
print(model.intercepts_[1])


print("\nJumlah iterasi:", model.n_iter_)
print("Loss terakhir:", model.loss_)
print("Akurasi:", accuracy * 100, "%")


print("\nConfusion Matrix:")
print(cm)
