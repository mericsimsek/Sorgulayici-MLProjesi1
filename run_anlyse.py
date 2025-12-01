import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import numpy as np

print("Analiz script'i çalışıyor...")
df_raw = pd.read_csv("data/house_prices_train.csv") # Veya Bangalore verisi
df_analysis_outlier = df_raw.copy()

# --- TETİKLEYİCİ 7: AYKIRI DEĞER ANALİZİ ---

print("Tetikleyici 7 ('bedroom'/'bath' aykırı değerleri) analiz ediliyor...")

# 1. Önce genel bir bakalım
print("\n--- 'bedroom' (bhk) Dağılımı ---")
print(df_analysis_outlier['bhk'].value_counts().sort_index(ascending=False).head(10))

print("\n--- 'bath' (banyo) Dağılımı ---")
print(df_analysis_outlier['bath'].value_counts().sort_index(ascending=False).head(10))


# 2. Şüpheli evleri "sorguya çekme" (En Önemli Kısım)
# 40'tan fazla odası OLAN VEYA 20'den fazla banyosu OLAN evlere bakalım
suspicious_homes = df_analysis_outlier[
    (df_analysis_outlier['bhk'] > 20) | (df_analysis_outlier['bath'] > 20)
]

print("\n--- Şüpheli (Aykırı) Evlerin İncelenmesi ---")
# Bu evlerin diğer özelliklerine (özellikle metrekare) bakalım
print(suspicious_homes[['bhk', 'bath', 'total_sqft', 'price']])