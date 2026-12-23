import pandas as pd

df = pd.DataFrame({
    'Karyawan': ['K1','K2','K3','K4','K5'],
    'X (Tahun)': [1,2,3,4,5],
    'Y (Juta)': [3,5,6,8,9]
 })

df['X^2']= df['X (Tahun)'] ** 2
df['Y^2']= df['Y (Juta)'] ** 2
df['XY'] = df['X (Tahun)'] * df['Y (Juta)']
print(df.to_string(index=False))
print("")
print("================================")
print("")
import numpy as np
n=5; sx=15; sy=31; sx2=55; sy2=215; sxy=108;

pembilang = (n * sxy) - (sx * sy)
penyebut_x = (n * sx2) - (sx ** 2)
penyebut_y = (n * sy2) - (sy ** 2)

b = pembilang / penyebut_x
a = (sy - (b * sx)) / n
r =  pembilang /np.sqrt(penyebut_x * penyebut_y)
r2 = r**2

print(f'persamaan regresi: {a:.4f} + {b:.4f}X')
print(f'korelasi pearson: {r:.4f} (sangat kuat positif)')
print(f'determinasi r^2: {r2:.4f} ({r2*100:.2f}%)')
print("")
print("================================")
print("")
from sklearn.linear_model import LinearRegression
from scipy import stats

X = df[['X (Tahun)']]
y = df['Y (Juta)']

model = LinearRegression()
model.fit(X,y)

b_sklearn = model.coef_[0]
a_sklearn = model.intercept_
r2_sklearn = model.score(X, y)
pred_6_thn = model.predict([[6]])[0]

sp_slope, sp_intercept, sp_r, sp_p, sp_err = stats.linregress(df['X (Tahun)'], df['Y (Juta)'])
print(f'slope sklearn: {b_sklearn:.4f} | scipy: {sp_slope:.4f}')
print(f'intercept: {a_sklearn:.4f} | scipy: {sp_intercept:.4f}')
print(f'korelasi (r): {np.sqrt(r2_sklearn):.4f} | scipy: {sp_r:.4f}')