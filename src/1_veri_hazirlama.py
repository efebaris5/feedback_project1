import pandas as pd
import re
from sklearn.model_selection import train_test_split

print("="*60)
print("VERİ HAZIRLAMA BAŞLADI")
print("="*60)

# 1. Veriyi yükleyelim
print("\n📂 Veri dosyası yükleniyor...")
df = pd.read_csv('data/veriler.csv', encoding='utf-8', header=None, names=['yorum', 'feedback_var'])

print(f"✅ Veri yüklendi! Toplam {len(df)} yorum var.")
print(f"\nİlk 3 yorum:")
print(df.head(3))

# Feedback dağılımını kontrol edelim
print("\n📊 Feedback dağılımı:")
print(df['feedback_var'].value_counts())
print(f"  - Feedback YOK (0): {(df['feedback_var']==0).sum()} adet")
print(f"  - Feedback VAR (1): {(df['feedback_var']==1).sum()} adet")


# 2. Metin temizleme fonksiyonu
def metni_temizle(metin):
    """Yorumu temizler ve küçük harfe çevirir"""
    metin = str(metin).lower()  # Küçük harfe çevir
    metin = re.sub(r'[^\w\s]', '', metin)  # Noktalama işaretlerini kaldır
    metin = re.sub(r'\s+', ' ', metin)  # Fazla boşlukları temizle
    return metin.strip()


# 3. Temizleme işlemini uygula
print("\n🧹 Metinler temizleniyor...")
df['yorum_temiz'] = df['yorum'].apply(metni_temizle)

print("✅ Temizleme tamamlandı!")
print("\nÖrnek:")
print(f"Orijinal : {df['yorum'].iloc[1]}")
print(f"Temiz    : {df['yorum_temiz'].iloc[1]}")


# 4. Veriyi eğitim ve test olarak ayıralım
print("\n✂️ Veri eğitim ve test olarak ayrılıyor...")

X = df['yorum_temiz']  # Yorumlar (girdi)
y = df['feedback_var']  # Etiketler (çıktı: 0 veya 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,  # %20'si test için
    random_state=42,  # Tekrarlanabilir sonuçlar için
    
)

print(f"✅ Ayırma tamamlandı!")
print(f"  📚 Eğitim seti: {len(X_train)} örnek")
print(f"  📝 Test seti  : {len(X_test)} örnek")


# 5. Verileri kaydedelim
print("\n💾 Dosyalar kaydediliyor...")

train_df = pd.DataFrame({
    'yorum': X_train,
    'feedback_var': y_train
})
test_df = pd.DataFrame({
    'yorum': X_test,
    'feedback_var': y_test
})

train_df.to_csv('data/train.csv', index=False, encoding='utf-8')
test_df.to_csv('data/test.csv', index=False, encoding='utf-8')

print("✅ Dosyalar kaydedildi:")
print("  📁 data/train.csv")
print("  📁 data/test.csv")

print("\n" + "="*60)
print("VERİ HAZIRLAMA TAMAMLANDI! ✨")
print("="*60)
print("\nŞimdi model eğitimi için hazırsınız!")