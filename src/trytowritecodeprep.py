import pandas as pd
import numpy as np
from haversine import haversine, Unit
import re

print("preprocess.py modülü yüklendi.")

def cleantotalsqrt(sqrt_str):
    if pd.isna(sqrt_str):
        return np.nan
    
    tokens=str(sqrt_str).split(" - ")
    if len(tokens)==2:
        try:
            return (float(tokens[0]) + float(tokens[1])) / 2
        except ValueError:
            return np.nan
    
    try:
        cleansqrt=re.sub(r"[^0-9]\.", "", str(sqrt_str))
        if cleansqrt:
            return float(cleansqrt)
        else:
            return np.nan
        
    except ValueError:
        return np.nan
    
def apply_featureeng(df_raw:pd.DataFrame) -> pd.DataFrame:

    
    # --- Tetikleyici 5 (society) ---
    df['is_in_society'] = (~df['society'].isnull()).astype('int8') 
    df['bhk'] = df['size'].str.split(' ').str[0]
    df['bhk'] = pd.to_numeric(df['bhk'], errors='coerce')
    
    # --- Tetikleyici 6 (balcony) ---
    df['balcony'] = df['balcony'].fillna(0)
    df['balcony'] = df['balcony'].astype(str) 
    
    # --- Tetikleyici 7 (Pipeline dışına taşındı) ---
    
    # --- Tetikleyici 14 (Bellek Yönetimi - Downcasting) ---
    df['bhk'] = pd.to_numeric(df['bhk'], downcast='integer')
    df['bath'] = pd.to_numeric(df['bath'], downcast='integer')

    # --- Tetikleyici 15 & 17 (Çoklu Doğrusallık Çözümü) ---
    df['total_sqft'] = df['total_sqft'].apply(cleantotalsqrt)
    df['bhk_safe'] = df['bhk'].replace(0, 1)
    df['sqft_per_bhk'] = df['total_sqft'] / df['bhk_safe']
    print("Tetikleyici 15/17 (sqft_per_bhk) uygulandı.")
    
    # --- Tetikleyici 20 (İPTAL EDİLDİ) ---
    print("Tetikleyici 20 (Geo-distance) atlandı. T11 (Target Encoding) kullanılacak.")
    
    # --- SON TEMİZLİK (GÜNCELLENDİ) ---
    # 'location' SÜTUNUNU KORUYORUZ (Target Encoding için gerekli)
    df = df.drop(['society', 'total_sqft', 'bhk_safe'], axis=1, errors='ignore')
    
    df['plot_area_sqft'] = df.apply(
        lambda row: row['sqft_per_bhk'] if row['area_type'] == 'Plot Area' else 0, 
        axis=1
    )
    
    # 'apartment_sqft' = Eğer ev 'Plot Area' DEĞİLSE, ferahlığı al,
    #                     değilse 0 (villa) olarak ata.
    df['apartment_sqft'] = df.apply(
        lambda row: row['sqft_per_bhk'] if row['area_type'] != 'Plot Area' else 0, 
        axis=1
    )

    return df