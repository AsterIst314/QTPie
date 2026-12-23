import pandas as pd
import numpy as np
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder

# 1. Menyiapkan Data Latih (Training Data) dari Gambar
data_latih = {
    'ID': [f'M-{i:02d}' for i in range(1, 15)],
    'IPK': ['Tinggi', 'Tinggi', 'Tinggi', 'Sedang', 'Tinggi', 'Sedang', 'Sedang', 'Tinggi',
            'Sedang', 'Sedang', 'Tinggi', 'Sedang', 'Sedang', 'Sedang'],
    'Ekonomi_Ortu': ['Kurang Mampu', 'Mampu', 'Kurang Mampu', 'Kurang Mampu', 'Kurang Mampu',
                     'Kurang Mampu', 'Mampu', 'Kurang Mampu', 'Mampu', 'Kurang Mampu',
                     'Mampu', 'Mampu', 'Mampu', 'Mampu'],
    'Organisasi': ['Aktif', 'Aktif', 'Tidak Aktif', 'Aktif', 'Aktif',
                   'Aktif', 'Aktif', 'Aktif', 'Tidak Aktif', 'Tidak Aktif',
                   'Tidak Aktif', 'Tidak Aktif', 'Aktif', 'Tidak Aktif'],
    'Status_Beasiswa': ['DITERIMA', 'DITERIMA', 'DITERIMA', 'DITERIMA', 'DITERIMA',
                        'DITERIMA', 'DITERIMA', 'DITERIMA', 'DITOLAK', 'DITOLAK',
                        'DITOLAK', 'DITOLAK', 'DITOLAK', 'DITOLAK']
}

df = pd.DataFrame(data_latih)

# 2. Data Uji Dewi Lestari
data_uji = {
    'Nama': ['Dewi Lestari'],
    'IPK': ['Sedang'],                # 3.28 masuk kategori Sedang
    'Ekonomi_Ortu': ['Kurang Mampu'],
    'Organisasi': ['Aktif']
}
df_uji = pd.DataFrame(data_uji)

# 3. Encoding Kategorikal untuk Scikit-Learn
encoder = OrdinalEncoder()
X_train = encoder.fit_transform(df[['IPK', 'Ekonomi_Ortu', 'Organisasi']])
y_train = df['Status_Beasiswa']

X_test = encoder.transform(df_uji[['IPK', 'Ekonomi_Ortu', 'Organisasi']])

# 4. Model Categorical Naive Bayes
model = CategoricalNB(alpha=1e-10) # alpha kecil untuk matching probabilitas manual
model.fit(X_train, y_train)

prediksi = model.predict(X_test)[0]
probabilitas = model.predict_proba(X_test)[0]

print("=== DATA KANDIDAT UJI ===")
print(f"Nama             : {df_uji['Nama'][0]}")
print(f"IPK              : {df_uji['IPK'][0]} (3.28)")
print(f"Ekonomi Ortu     : {df_uji['Ekonomi_Ortu'][0]}")
print(f"Organisasi       : {df_uji['Organisasi'][0]}")

print("\n=== HASIL CLASSIFIER NAIVE BAYES ===")
print(f"Status Beasiswa  : {prediksi}")
print(f"Probabilitas DITERIMA : {probabilitas[0]*100:.2f}%")
print(f"Probabilitas DITOLAK  : {probabilitas[1]*100:.2f}%")