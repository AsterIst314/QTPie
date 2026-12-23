import pandas as pd
import numpy as np
from sklearn.cluster import KMeans

# 1. Menyiapkan Data Mahasiswa dari Tabel
data = {
    'NIM/ID': ['S-01', 'S-02', 'S-03', 'S-04', 'S-05', 'S-06', 'S-07', 'S-08'],
    'Nama': ['Agus Pratama', 'Bella Safitri', 'Caca Handayani', 'Dodi Setiawan',
             'Ema Wulandari', 'Ferry Irawan', 'Gina Melati', 'Haris Munandar'],
    'X1_UTS': [1, 2, 2, 3, 6, 7, 7, 8],
    'X2_UAS': [2, 1, 3, 2, 7, 6, 8, 7]
}

df = pd.DataFrame(data)
X = df[['X1_UTS', 'X2_UAS']].values

# 2. Inisialisasi Centroid Awal (C1 = S-01, C2 = S-08)
init_centroids = np.array([
    [1, 2],  # Centroid 1
    [8, 7]   # Centroid 2
])

# 3. Model KMeans (K = 2)
kmeans = KMeans(n_clusters=2, init=init_centroids, n_init=1, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

# Mengatur nama cluster agar mudah dipahami
cluster_map = {0: 'Cluster 1 (Nilai Rendah / Perlu Remedial)', 1: 'Cluster 2 (Nilai Tinggi / Lulus Unggul)'}
df['Hasil_Cluster'] = df['Cluster'].map(cluster_map)

# 4. Menghitung Jarak Euclidean ke Masing-Masing Centroid Akhir
centroids_final = kmeans.cluster_centers_
df['Jarak_ke_C1'] = np.sqrt((df['X1_UTS'] - centroids_final[0][0])**2 + (df['X2_UAS'] - centroids_final[0][1])**2)
df['Jarak_ke_C2'] = np.sqrt((df['X1_UTS'] - centroids_final[1][0])**2 + (df['X2_UAS'] - centroids_final[1][1])**2)

print("=== HASIL CLUSTERING K-MEANS (K=2) ===")
print(df[['NIM/ID', 'Nama', 'X1_UTS', 'X2_UAS', 'Hasil_Cluster']].to_string(index=False))

print("\n=== CENTROID AKHIR ===")
print(f"Centroid 1 (Rendah) : {centroids_final[0]}")
print(f"Centroid 2 (Tinggi) : {centroids_final[1]}")