import pandas as pd
import numpy as np
import joblib
import os
import lightgbm as lgbm
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
# import shap # Bu mimari için SHAP karmaşıktır, şimdilik kapalı
import category_encoders as ce 

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from lightgbm import LGBMClassifier 

# === YENİ İçe Aktarma ===
from sklearn.base import clone

# Olası pipeline uyarılarını bastır
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
warnings.filterwarnings('ignore', category=FutureWarning) 

# === BÖLÜM 0: "BÖL VE FETHEt" MODELİNİN TANIMLANMASI ===
# (Bu sınıf aynı kalıyor, dokunmayın)
class LuxeEnsembleModel:
    """
    Bu özel model sınıfı, "Böl ve Fethet" stratejimizi yönetir.
    Bir sınıflandırıcı ve iki regresör (Normal ve Lüks) barındırır.
    """
    def __init__(self, classifier_pipeline, regressor_normal_pipeline, regressor_luxe_pipeline):
        self.classifier = classifier_pipeline
        self.regressor_normal = regressor_normal_pipeline
        self.regressor_luxe = regressor_luxe_pipeline
        print("LuxeEnsembleModel başlatıldı (3-modelli sistem).")

    def fit(self, X_train, y_train_classifier, X_train_normal, y_train_normal, X_train_luxe, y_train_luxe):
        """Üç modeli de ayrı veri setleriyle eğitir."""
        
        print("\n[Adım 1/3] Sınıflandırıcı (Classifier) eğitiliyor...")
        self.classifier.fit(X_train, y_train_classifier)
        
        print("[Adım 2/3] 'Normal Ev' Regresörü eğitiliyor...")
        self.regressor_normal.fit(X_train_normal, y_train_normal)
        
        print("[Adım 3/3] 'Lüks Ev' Regresörü eğitiliyor...")
        self.regressor_luxe.fit(X_train_luxe, y_train_luxe)
        
        print("Tüm 3 modelin eğitimi tamamlandı.")

    def predict(self, X):
        """
        Tahmin etme (yönlendirme) mantığı.
        Önce sınıflandırıcıya sorar, sonra ilgili regresöre yönlendirir.
        """
        
        # 1. Adım: Hangi evlerin lüks olduğunu tahmin et (0 veya 1)
        luxe_predictions = self.classifier.predict(X)
        
        # 2. Adım: Her iki regresörden de tüm X için tahmin al (log'lu)
        normal_price_preds = self.regressor_normal.predict(X)
        luxe_price_preds = self.regressor_luxe.predict(X)
        
        # 3. Adım: Yönlendirme (Routing)
        final_predictions = np.where(
            luxe_predictions == 1,  # Koşul (Lüks mü?)
            luxe_price_preds,       # Evet ise
            normal_price_preds      # Hayır ise
        )
        
        return final_predictions

    def save(self, directory="models/ensemble_v1"):
        """Üç modeli de ayrı dosyalara kaydeder."""
        os.makedirs(directory, exist_ok=True)
        joblib.dump(self.classifier, os.path.join(directory, "classifier.joblib"))
        joblib.dump(self.regressor_normal, os.path.join(directory, "regressor_normal.joblib"))
        joblib.dump(self.regressor_luxe, os.path.join(directory, "regressor_luxe.joblib"))
        print(f"3 model '{directory}' klasörüne kaydedildi.")

    @classmethod
    def load(cls, directory="models/ensemble_v1"):
        """Üç modeli de yükler ve sınıfı yeniden oluşturur."""
        classifier = joblib.load(os.path.join(directory, "classifier.joblib"))
        regressor_normal = joblib.load(os.path.join(directory, "regressor_normal.joblib"))
        regressor_luxe = joblib.load(os.path.join(directory, "regressor_luxe.joblib"))
        
        model_instance = cls(classifier, regressor_normal, regressor_luxe)
        print(f"3Klonlanmış 3 model '{directory}' klasöründen başarıyla yüklendi.")
        return model_instance


def main():
    """Ana 'Böl ve Fethet' eğitim script'i"""
    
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

    
    # === BÖLÜM 2: VERİ HAZIRLIĞI (YENİ) ===
    # (Bu bölüm aynı kalıyor)
    LUXE_THRESHOLD = 500 
    df_processed['y_classifier'] = (df_processed['price'] > LUXE_THRESHOLD).astype(int)
    y = np.log1p(df_processed['price']) 
    y_classifier = df_processed['y_classifier']
    X = df_processed.drop(['price', 'date_obj', 'y_classifier'], axis=1, errors='ignore') 
    print(f"\nVeri seti {LUXE_THRESHOLD} Lakh sınırına göre bölünüyor:")
    print(y_classifier.value_counts())

    
    # === BÖLÜM 3: PİPELİNE TANIMLAMA (GÜNCELLENDİ) ===
    
    # (T26 ve T11'i içeren bir önceki versiyonla aynı)
    numeric_features = [
        'is_in_society', 'bhk', 'bath', 
        'sqft_per_bhk', 'plot_area_sqft', 'apartment_sqft'
    ]
    categorical_features = ['area_type', 'balcony']
    high_cardinality_features = ['location']
    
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
    
    # === DÜZELTME BURADA ===
    # Artık 'base_pipeline_steps' adında paylaşılan bir liste KULLANMIYORUZ.
    # Her pipeline'ı, 'clone()' kullanarak sıfırdan ve bağımsız olarak tanımlıyoruz.
    
    # Klonlanacak temel bileşenleri tanımla
    feat_eng_transformer = FunctionTransformer(apply_feature_engineering, validate=False)

    print("\nTemel bileşenler (feature_eng + preprocessor) tanımlandı.")

    
    # === BÖLÜM 4: VERİYİ EĞİTİM VE TEST OLARAK BÖLME (YENİ) ===
    # (Bu bölüm aynı kalıyor)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    y_classifier_train = y_classifier.loc[y_train.index]
    y_classifier_test = y_classifier.loc[y_test.index] 
    
    print(f"\nEğitim Seti: {len(X_train)}, Test Seti: {len(X_test)}")

    train_normal_mask = (y_classifier_train == 0)
    X_train_normal = X_train[train_normal_mask]
    y_train_normal = y_train[train_normal_mask]
    
    train_luxe_mask = (y_classifier_train == 1)
    X_train_luxe = X_train[train_luxe_mask]
    y_train_luxe = y_train[train_luxe_mask]
    
    print(f"Eğitim verisi bölündü:")
    print(f"  Normal Ev (<= {LUXE_THRESHOLD}L): {len(y_train_normal)} adet")
    print(f"  Lüks Ev (> {LUXE_THRESHOLD}L):   {len(y_train_luxe)} adet")

    
    # === BÖLÜM 5: 3 MODELİ OLUŞTURMA VE EĞİTME (GÜNCELLENDİ) ===
    
    # Model 1: Sınıflandırıcı (Lüks mü? Değil mi?)
    classifier_pipeline = Pipeline([
        ('feature_eng', clone(feat_eng_transformer)),
        ('preprocessor', clone(preprocessor)),
        ('model', LGBMClassifier(random_state=42, n_jobs=-1, class_weight='balanced'))
    ])
    
    # Model 2: Normal Ev Regresörü (Fiyat < 500L)
    regressor_normal_pipeline = Pipeline([
        ('feature_eng', clone(feat_eng_transformer)),
        ('preprocessor', clone(preprocessor)),
        ('model', lgbm.LGBMRegressor(random_state=42, n_jobs=-1, verbosity=-1,
                                     n_estimators=150, learning_rate=0.05, num_leaves=31))
    ])
    
    # Model 3: Lüks Ev Regresörü (Fiyat > 500L)
    regressor_luxe_pipeline = Pipeline([
        ('feature_eng', clone(feat_eng_transformer)),
        ('preprocessor', clone(preprocessor)),
        ('model', lgbm.LGBMRegressor(random_state=42, n_jobs=-1, verbosity=-1,
                                     n_estimators=250, learning_rate=0.05, num_leaves=70))
    ])
    
    # Ana Ensemble Modelimizi oluşturuyoruz
    ensemble_model = LuxeEnsembleModel(
        classifier_pipeline=classifier_pipeline,
        regressor_normal_pipeline=regressor_normal_pipeline,
        regressor_luxe_pipeline=regressor_luxe_pipeline
    )
    
    # ... ve 3 modeli de eğitiyoruz
    ensemble_model.fit(
        X_train, y_classifier_train,
        X_train_normal, y_train_normal,
        X_train_luxe, y_train_luxe
    )
    
    # === BÖLÜM 6 & 7 & 8: SONUÇLAR, KAYDETME, DEĞERLENDİRME ===
    # (Bu bölümlerin hiçbiri değişmedi)
    
    print("\n" + "="*30)
    print(f"EĞİTİM SONUÇLARI")
    print("="*30)
    
    ensemble_model.save(directory="models/ensemble_v1")
    
    print("\n" + "="*30)
    print("NİHAİ MODEL DEĞERLENDİRME (Tetikleyici 21)")
    print("="*30)

    y_pred_log = ensemble_model.predict(X_test)
    
    y_test_gercek = np.expm1(y_test)
    y_pred_gercek = np.expm1(y_pred_log)

    final_score = r2_score(y_test, y_pred_log) 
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
    plt.title("Hata (Residual) Grafiği (Tetikleyici 22) - BÖL ve FETHET")
    
    os.makedirs("reports", exist_ok=True)
    residual_plot_path = "reports/residual_plot_ensemble.png"
    plt.savefig(residual_plot_path)
    print(f"Hata grafiği '{residual_plot_path}' olarak kaydedildi.")
    plt.show()

    print("\n" + "="*30)
    print("SHAP MODEL YORUMLAMA (Tetikleyici 25)")
    print("="*30)
    print("SHAP analizi bu mimari için karmaşıktır.")
    print(f"Asıl başarı metriği '{residual_plot_path}' grafiği ve RMSE/MAE skorlarıdır.")
    
    print("\nTüm işlemler tamamlandı.")


if __name__ == "__main__":
    # Gerekli kütüphanelerin yüklü olduğundan emin ol:
    # pip install category_encoders lightgbm
    main()