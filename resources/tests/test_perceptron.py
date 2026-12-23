from sklearn.linear_model import Perceptron
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score


# Data input untuk logika AND
training_data = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])
# Label keluaran untuk logika AND XOR
#labels = np.array([-1, 1, 1, -1])
labels = np.array([-1,-1, -1, 1])


# Inisialisasi model Perceptron
perceptron = Perceptron(max_iter=10000,eta0=1, random_state=128)


# Latih Perceptron dengan data
perceptron.fit(training_data,labels)


# Tes hasil Perceptron
print("Hasil Perceptron:")
output = perceptron.predict(training_data)
print(output)
accuracy = accuracy_score(labels,output)
print(f'Akurasi: {accuracy * 100:.2f}%')


# Menampilkan bobot terakhir
print("Bobot (Weight) Terakhir:")
print(perceptron.coef_)


# Menampilkan bias terakhir
print("Bias (Intercept) Terakhir:")
print(perceptron.intercept_)

print("")
print("================================")
print("================================")
print("")
from sklearn.linear_model import Perceptron
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split


import numpy as np
import pandas as pd


# Memuat dataset Breast Cancer
data = load_breast_cancer()


X = data.data
y = data.target


print("Nama kelas:", data.target_names)
print("Jumlah data:", X.shape[0])
print("Jumlah fitur:", X.shape[1])


# Membagi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,test_size=0.2,
)


# Inisialisasi model Perceptron
perceptron = Perceptron(
    max_iter=30000,
    eta0=1,
    random_state=729
)


# Melatih Perceptron
perceptron.fit(X_train, y_train)


# Melakukan prediksi
print("\nHasil Perceptron:")


output = perceptron.predict(X_test)


print(output)


# Menghitung akurasi
accuracy = accuracy_score(y_test, output)


print(f"\nAkurasi: {accuracy * 100:.2f}%")


# Menampilkan bobot terakhir
print("\nBobot (Weight) Terakhir:")
print(perceptron.coef_)


# Menampilkan bias terakhir
print("\nBias (Intercept) Terakhir:")
print(perceptron.intercept_)


# Menampilkan jumlah epoch
print("\nJumlah Epoch:")
print(perceptron.n_iter_)
print("")
print("================================")
print("================================")
print("")
from sklearn.linear_model import Perceptron
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


import numpy as np
import pandas as pd


# ==========================================
# Memuat dataset Iris
# ==========================================


iris = load_iris()


X = iris.data
y = iris.target


# Menampilkan nama kelas
print("Nama kelas:", iris.target_names)
print("Nama fitur:", iris.feature_names)


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2
)


# ==========================================
# Inisialisasi model Perceptron
# ==========================================


perceptron = Perceptron(
    max_iter=20000,
    eta0=1,
    random_state=35
)


# ==========================================
# Melatih model Perceptron
# ==========================================


perceptron.fit(X_train, y_train)


# ==========================================
# Melakukan prediksi
# ==========================================


print("\nHasil Perceptron:")


output = perceptron.predict(X_test)


print(output)


# ==========================================
# Menghitung akurasi
# ==========================================


accuracy = accuracy_score(y_test, output)


print(f'Akurasi: {accuracy * 100:.2f}%')


# ==========================================
# Menampilkan bobot terakhir
# ==========================================


print("\nBobot (Weight) Terakhir:")
print(perceptron.coef_)


# ==========================================
# Menampilkan bias terakhir
# ==========================================


print("\nBias (Intercept) Terakhir:")
print(perceptron.intercept_)


# ==========================================
# Menampilkan jumlah epoch
# ==========================================


print("\nJumlah epoch:")
print(perceptron.n_iter_)


# ==========================================
# 11. Menampilkan tabel hasil prediksi
# ==========================================


hasil = pd.DataFrame({
    'Kelas Aktual': iris.target_names[y_test],
    'Kelas Prediksi': iris.target_names[output]
})
