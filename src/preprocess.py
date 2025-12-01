# src/preprocess.py

import pandas as pd
import numpy as np
from haversine import haversine, Unit
import re

print("preprocess.py modülü yüklendi.")

# --- KRİTİK YARDIMCI FONKSİYON ---
def clean_total_sqft(sqft_str):
    """
    '1015 - 1140' gibi aralıkları ortalamasına dönüştürür.
    '1500 Sq. Meter' gibi metinleri dönüştürür.
    """
    if pd.isna(sqft_str):
        return np.nan
    
    # Aralık (örn: "1015 - 1140")
    tokens = str(sqft_str).split(' - ')
    if len(tokens) == 2:
        try:
            return (float(tokens[0]) + float(tokens[1])) / 2
        except ValueError:
            return np.nan
    
    # "1500 Sq. Meter", "4 Bedroom" vb. formatları çöz
    try:
        cleaned_str = re.sub(r"[^0-9\.]", "", str(sqft_str))
        if cleaned_str:
            return float(cleaned_str)
        else:
            return np.nan
    except ValueError:
        return np.nan

# --- ANA ÖN İŞLEME FONKSİYONU ---
def apply_feature_engineering(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Bu fonksiyon, (Aşama 2) tüm ön işleme kararlarımızı
    (Tetikleyici 5, 6, 14, 15, 17, 26) uygular. (T7 çıkarıldı, T20 iptal edildi)
    """
    print("Ciddi Ön İşleme (Pipeline Adım 1) başlıyor...")
    
    df = df_raw.copy()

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
    df['total_sqft'] = df['total_sqft'].apply(clean_total_sqft)
    df['bhk_safe'] = df['bhk'].replace(0, 1)
    df['sqft_per_bhk'] = df['total_sqft'] / df['bhk_safe']
    print("Tetikleyici 15/17 (sqft_per_bhk) uygulandı.")
    
    # --- Tetikleyici 20 (İPTAL EDİLDİ) ---
    print("Tetikleyici 20 (Geo-distance) atlandı. T11 (Target Encoding) kullanılacak.")
    
    # --- SON TEMİZLİK (GÜNCELLENDİ) ---
    # 'location' SÜTUNUNU KORUYORUZ (Target Encoding için gerekli)
    df = df.drop(['society', 'total_sqft', 'bhk_safe'], axis=1, errors='ignore')
    
    
    # === YENİ BÖLÜM ===
    # --- Tetikleyici 26 (Feature Interaction) - YENİ EKLENDİ ---
    # Huni sorununu (T22) çözmek için 'Plot Area' (Arsa/Villa)
    # ve 'sqft_per_bhk' (ferahlık) arasında bir etkileşim yaratıyoruz.
    # Bu, lüks evlerin neden pahalı olduğunu modelin anlamasına yardımcı olacak.
    
    print("Tetikleyici 26 (Özellik Etkileşimi) uygulanıyor...")
    
    # 'area_type' ham veriden gelir, 'sqft_per_bhk' bu fonksiyonda oluşturuldu.
    
    # 'plot_area_sqft' = Eğer ev 'Plot Area' ise, ferahlığı (sqft_per_bhk) al, 
    #                     değilse 0 (apartman) olarak ata.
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
    
    print("Ciddi Ön İşleme tamamlandı (SATIR SİLMEDEN, LOKASYON KORUNARAK, T26 İLE).")
    return df