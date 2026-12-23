import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

# 1. Menyiapkan Data Karyawan Latih (Training Data)
data_latih = {
    'ID': ['K01', 'K02', 'K03', 'K04', 'K05', 'K06', 'K07', 'K08', 'K09', 'K10'],
    'Nama': ['Andi Pratama', 'Budi Santoso', 'Citra Lestari', 'Deni Setiawan', 'Eka Saputri',
             'Ferry Gunawan', 'Gita Permata', 'Hadi Kusuma', 'Indah Wahyuni', 'Joko Wibowo'],
    'Skor_KPI': [9, 8, 8, 7, 6, 6, 5, 4, 4, 3],
    'Skor_Kepemimpinan': [8, 8, 6, 7, 8, 5, 6, 5, 4, 3],
    'Status': [
        'LAYAK PROMOSI', 'LAYAK PROMOSI', 'LAYAK PROMOSI', 'LAYAK PROMOSI', 'LAYAK PROMOSI',
        'TUNDA PROMOSI', 'TUNDA PROMOSI', 'TUNDA PROMOSI', 'TUNDA PROMOSI', 'TUNDA PROMOSI'
    ]
}

df_latih = pd.DataFrame(data_latih)

# 2. Menyiapkan Data Kandidat Uji (Test Data)
data_uji = {
    'ID': ['K11'],
    'Nama': ['Rudy Hartono'],
    'Skor_KPI': [7],
    'Skor_Kepemimpinan': [6]
}

df_uji = pd.DataFrame(data_uji)

# 3. Menghitung Jarak Euclidean secara Manual ke Semua Data Latih
x_uji = df_uji['Skor_KPI'].values[0]
y_uji = df_uji['Skor_Kepemimpinan'].values[0]

df_latih['Jarak_Euclidean'] = np.sqrt(
    (df_latih['Skor_KPI'] - x_uji)**2 + (df_latih['Skor_Kepemimpinan'] - y_uji)**2
)

# Urutkan berdasarkan jarak terdekat
df_sorted = df_latih.sort_values(by='Jarak_Euclidean').reset_index(drop=True)

# print("=== TABEL JARAK EUCLIDEAN TERHADAP K11 (Rudy Hartono) ===")
# print(df_sorted[['ID', 'Nama', 'Skor_KPI', 'Skor_Kepemimpinan', 'Status', 'Jarak_Euclidean']])

# 4. Prediksi Menggunakan scikit-learn (misal K = 3)
X_train = df_latih[['Skor_KPI', 'Skor_Kepemimpinan']]
y_train = df_latih['Status']
X_test = df_uji[['Skor_KPI', 'Skor_Kepemimpinan']]

k = 3
knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train, y_train)
prediksi = knn.predict(X_test)[0]

print(f"\n=== HASIL PREDIKSI KNN (K={k}) ===")
print(f"Kandidat : {df_uji['Nama'].values[0]} (KPI: {x_uji}, Kepemimpinan: {y_uji})")
print(f"Status Kelayakan : {prediksi}")