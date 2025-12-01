import pandas as pd
import numpy as np
import joblib
import os
import lightgbm as lgbm
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
import shap 
import category_encoders as ce # Target Encoding için GEREKLİ

# Tüm modellerimizi import ediyoruz
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Olası pipeline uyarılarını bastır
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
warnings.filterwarnings('ignore', category=FutureWarning) 

def main():
    """Ana eğitim, değerlendirme ve yorumlama script'i"""
    
    # === BÖLÜM 1: VERİ YÜKLEME VE T7 AYIKLAMA ===
    # (Bu bölüm aynı kalıyor)
    print("Veri yükleniyor ve T7 ayıklaması yapılıyor...")
    try:
        df_raw = pd.read_csv("notebooks/m1.csv")
    except FileNotFoundError:
        print("Hata: 'notebooks/m1.csv' dosyası bulunamadı.")
        return

    df_raw['date_obj'] = pd.to_datetime(df_raw['availability'], format='%d-%b', errors='coerce')
    median_date = df_raw['date_obj'].median()
    df_raw['date_obj'] = df_raw['date_obj'].fillna(median_date)
    df_sorted = df_raw.sort_values('date_obj')

    print("Aykırı değerler (T7) ana veriden temizleniyor...")
    temp_bhk = pd.to_numeric(df_sorted['size'].str.split(' ').str[0], errors='coerce')
    temp_bath = pd.to_numeric(df_sorted['bath'], errors='coerce')
    original_rows = df_sorted.shape[0]
    bhk_mask = (temp_bhk < 20) | (temp_bhk.isna())
    bath_mask = (temp_bath < 20) | (temp_bath.isna())
    df_processed = df_sorted[bhk_mask & bath_mask].copy()
    print(f"Aykırı veri hataları (T7) temizlendi. {original_rows - df_processed.shape[0]} satır atıldı.")

    y = np.log1p(df_processed['price']) 
    X = df_processed.drop(['price', 'date_obj'], axis=1, errors='ignore') 

    
    # === BÖLÜM 2: PİPELİNE TANIMLAMA (GÜNCELLENDİ) ===
    
    # --- YENİ (T26) ---
    # 'plot_area_sqft' ve 'apartment_sqft' eklendi.
    numeric_features = [
        'is_in_society', 'bhk', 'bath', 
        'sqft_per_bhk', 
        'plot_area_sqft',    # <-- YENİ (T26)
        'apartment_sqft'     # <-- YENİ (T26)
    ]
    
    categorical_features = ['area_type', 'balcony']
    high_cardinality_features = ['location']
    
    
    # Transformer'lar (Aynı)
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')), 
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')), 
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    high_card_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('target_encoder', ce.TargetEncoder(handle_unknown='value', smoothing=10)) 
    ])

    # Ana preprocessor (T11'i içeriyor)
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat_low', categorical_transformer, categorical_features),
            ('cat_high', high_card_transformer, high_cardinality_features) 
        ],
        remainder='drop'
    )

    try:
        from src.preprocess import apply_feature_engineering
    except ImportError:
        print("Hata: 'src/preprocess.py' dosyası bulunamadı veya import edilemedi.")
        exit()
        
    main_pipeline = Pipeline(steps=[
        ('feature_eng', FunctionTransformer(apply_feature_engineering, validate=False)),
        ('preprocessor', preprocessor),
        ('model', LinearRegression()) 
    ])

    
    # === BÖLÜM 3: EĞİTİM (GRIDSEARCHCV) ===
    # (HPO ayarlarını (T24) koruyoruz)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    print(f"\nEğitim Seti: {len(X_train)}, Test Seti: {len(X_test)}")

    tscv = TimeSeriesSplit(n_splits=5)
    
    search_space = [
        {
            'model': [LinearRegression()],
            'preprocessor__num__scaler': [StandardScaler(), 'passthrough'] 
        },
        {
            'model': [RandomForestRegressor(random_state=42, n_jobs=-1)],
            'model__n_estimators': [100, 150],
            'model__max_depth': [10, 20],
            'preprocessor__num__scaler': ['passthrough']
        },
        {
            'model': [lgbm.LGBMRegressor(random_state=42, n_jobs=-1, verbosity=-1)],
            'model__n_estimators': [150, 250],
            'model__learning_rate': [0.05, 0.1],
            'model__num_leaves': [31, 50, 70], # (T24 HPO)
            'preprocessor__num__scaler': ['passthrough']
        }
    ]
    
    grid_search = GridSearchCV(
        main_pipeline, 
        search_space,
        cv=tscv, 
        scoring='r2', 
        n_jobs=-1,
        verbose=2
    )

    print("\nResmi Model Karşılaştırması (LR vs RF vs LGBM) başlıyor...")
    grid_search.fit(X_train, y_train) 
    print("Karşılaştırma tamamlandı.")
    
    best_model = grid_search.best_estimator_
    
    # === BÖLÜM 4: SONUÇLAR VE KAYDETME ===
    # (Bu bölüm aynı kalıyor)
    final_score = best_model.score(X_test, y_test)
    
    print("\n" + "="*30)
    print(f"EĞİTİM SONUÇLARI")
    print("="*30)
    print(f"En İyi CV R² Skoru (Eğitimde): {grid_search.best_score_:.4f}")
    print(f"En İyi Model ve Parametreler: {grid_search.best_params_}") 
    print(f"\nNİHAİ SKOR (Görülmemiş Test Seti): {final_score:.4f}")
    
    os.makedirs("models", exist_ok=True)
    model_path = "models/best_price_model_v1.joblib"
    joblib.dump(best_model, model_path)
    print(f"\nEn iyi model (tüm pipeline) '{model_path}' olarak kaydedildi.")

    
    # === BÖLÜM 5: DEĞERLENDİRME (Tetikleyici 21 & 22) ===
    # (Bu bölüm aynı kalıyor)
    print("\n" + "="*30)
    print("NİHAİ MODEL DEĞERLENDİRME (Tetikleyici 21)")
    print("="*30)

    y_pred_log = best_model.predict(X_test)
    y_test_gercek = np.expm1(y_test)
    y_pred_gercek = np.expm1(y_pred_log)

    rmse = np.sqrt(mean_squared_error(y_test_gercek, y_pred_gercek))
    mae = mean_absolute_error(y_test_gercek, y_pred_gercek)

    print(f"Test Seti R² Skoru (Log'lu): {final_score:.4f}")
    print(f"RMSE (Kök Ortalama Kare Hata): {rmse:.2f} Lakh")
    print(f"MAE (Mutlak Ortalama Hata): {mae:.2f} Lakh")
    print(f"\nMAE Yorumu: Modelimiz, test setindeki evlerin fiyatını ortalama {mae:.2f} Lakh sapma ile tahmin etmektedir.")
    
    print("\nHata analizi grafiği (Residual Plot) oluşturuluyor...")
    hatalar = y_pred_gercek - y_test_gercek

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y_test_gercek, y=hatalar, alpha=0.5)
    plt.axhline(y=0, color='red', linestyle='--') 
    plt.xlabel("Gerçek Fiyatlar (Lakh)")
    plt.ylabel("Hatalar (Residuals) (Lakh)")
    plt.title("Hata (Residual) Grafiği (Tetikleyici 22)")
    
    os.makedirs("reports", exist_ok=True)
    residual_plot_path = "reports/residual_plot3.png"
    plt.savefig(residual_plot_path)
    print(f"Hata grafiği '{residual_plot_path}' olarak kaydedildi.")
    plt.show()


    # === BÖLÜM 6: YORUMLANABİLİRLİK (SHAP - Tetikleyici 25) - GÜNCELLENDİ ===
    
    print("\n" + "="*30)
    print("SHAP MODEL YORUMLAMA (Tetikleyici 25)")
    print("="*30)

    try:
        feature_eng_step = best_model.named_steps['feature_eng']
        preprocessor_step = best_model.named_steps['preprocessor']
        model_step = best_model.named_steps['model']
        
        X_train_step1 = feature_eng_step.transform(X_train)
        X_train_processed = preprocessor_step.transform(X_train_step1)
        
        
        # --- YENİ (SHAP ETİKET DÜZELTMESİ) ---
        print("Özellik isimleri 'preprocessor'dan dinamik olarak alınıyor...")
        raw_feature_names = preprocessor_step.get_feature_names_out()
        
        # 'cat_high__0'ı 'cat_high__location' olarak yeniden adlandır
        feature_names = [
            fn.replace('cat_high__0', 'cat_high__location') 
            for fn in raw_feature_names
        ]
        
        X_train_processed_df = pd.DataFrame(X_train_processed, columns=feature_names)
        # --- DÜZELTME SONU ---

        print("SHAP Explainer oluşturuluyor...")
        
        if isinstance(model_step, (lgbm.LGBMRegressor, RandomForestRegressor)):
            explainer = shap.TreeExplainer(model_step)
            shap_values = explainer.shap_values(X_train_processed_df)
            
            print("SHAP Özet Grafiği (Summary Plot) oluşturuluyor...")
            plt.figure(figsize=(10,8)) 
            # Not: Grafiği daha okunaklı hale getirmek için max_display=20 yapabilirsiniz
            shap.summary_plot(shap_values, X_train_processed_df, max_display=15, show=False)
            
            shap_plot_path = "reports/shap_summary_plot3.png"
            plt.savefig(shap_plot_path, bbox_inches='tight')
            print(f"SHAP grafiği '{shap_plot_path}' olarak kaydedildi.")
            plt.show()
            
        elif isinstance(model_step, LinearRegression):
            # ... (Lineer Regresyon SHAP kısmı aynı) ...
            explainer = shap.LinearExplainer(model_step, X_train_processed_df)
            shap_values = explainer.shap_values(X_train_processed_df)
            
            print("SHAP Özet Grafiği (Summary Plot) oluşturuluyor...")
            plt.figure(figsize=(10,8))
            shap.summary_plot(shap_values, X_train_processed_df, max_display=15, show=False)
            
            shap_plot_path = "reports/shap_summary_plot3.png"
            plt.savefig(shap_plot_path, bbox_inches='tight')
            print(f"SHAP grafiği '{shap_plot_path}' olarak kaydedildi.")
            plt.show()
            
        else:
            print(f"Uyarı: {type(model_step)} için otomatik SHAP seçilemedi.")

    except Exception as e:
        print(f"SHAP analizi sırasında bir hata oluştu: {e}")

    print("\nTüm işlemler tamamlandı.")


if __name__ == "__main__":
    # Gerekli kütüphanelerin yüklü olduğundan emin ol:
    # pip install category_encoders
    main()