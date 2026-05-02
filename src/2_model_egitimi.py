import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle

print("="*70)
print("MODEL EĞİTİMİ BAŞLADI")
print("="*70)

# 1. Veriyi yükleyelim
print("\n📚 Eğitim ve test verileri yükleniyor...")
train_df = pd.read_csv('data/train.csv', encoding='utf-8')
test_df = pd.read_csv('data/test.csv', encoding='utf-8')

X_train = train_df['yorum']
y_train = train_df['feedback_var']
X_test = test_df['yorum']
y_test = test_df['feedback_var']

print(f"✅ Veriler yüklendi!")
print(f"  Eğitim: {len(X_train)} örnek")
print(f"  Test  : {len(X_test)} örnek")


# 2. Metinleri sayısal vektörlere çevirelim (TF-IDF)
print("\n🔢 Metinler sayısal verilere dönüştürülüyor (TF-IDF)...")
print("   (Bu işlem kelimeleri sayılara çeviriyor)")

vectorizer = TfidfVectorizer(
    max_features=1000,  # En önemli 1000 kelime
    ngram_range=(1, 2),  # Tek kelimeler ve 2'li kombinasyonlar
    min_df=2  # En az 2 dokümanda geçen kelimeler
)

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

print(f"✅ Dönüşüm tamamlandı!")
print(f"   Toplam özellik sayısı: {X_train_vectorized.shape[1]}")


# 3. Model eğitelim - Naive Bayes
print("\n🤖 MODEL 1: Naive Bayes eğitiliyor...")
model_nb = MultinomialNB()
model_nb.fit(X_train_vectorized, y_train)
print("✅ Naive Bayes eğitimi tamamlandı!")


# 4. Model eğitelim - Logistic Regression
print("\n🤖 MODEL 2: Logistic Regression eğitiliyor...")
model_lr = LogisticRegression(max_iter=1000, random_state=42)
model_lr.fit(X_train_vectorized, y_train)
print("✅ Logistic Regression eğitimi tamamlandı!")


# 5. Modelleri test edelim
print("\n" + "="*70)
print("MODEL PERFORMANS SONUÇLARI")
print("="*70)

# Naive Bayes sonuçları
print("\n📊 NAIVE BAYES SONUÇLARI:")
print("-"*70)
y_pred_nb = model_nb.predict(X_test_vectorized)
acc_nb = accuracy_score(y_test, y_pred_nb)
print(f"Doğruluk (Accuracy): {acc_nb:.2%}")
print("\nDetaylı Rapor:")
print(classification_report(y_test, y_pred_nb, 
                          target_names=['Feedback YOK (0)', 'Feedback VAR (1)']))

# Logistic Regression sonuçları
print("\n📊 LOGISTIC REGRESSION SONUÇLARI:")
print("-"*70)
y_pred_lr = model_lr.predict(X_test_vectorized)
acc_lr = accuracy_score(y_test, y_pred_lr)
print(f"Doğruluk (Accuracy): {acc_lr:.2%}")
print("\nDetaylı Rapor:")
print(classification_report(y_test, y_pred_lr, 
                          target_names=['Feedback YOK (0)', 'Feedback VAR (1)']))


# 6. En iyi modeli seçelim
if acc_lr >= acc_nb:
    best_model = model_lr
    model_name = "Logistic Regression"
    best_acc = acc_lr
else:
    best_model = model_nb
    model_name = "Naive Bayes"
    best_acc = acc_nb

print("\n" + "="*70)
print(f"🏆 EN İYİ MODEL: {model_name} (Doğruluk: {best_acc:.2%})")
print("="*70)


# 7. Karışıklık matrisi
print(f"\n📈 {model_name} - Karışıklık Matrisi:")
if model_name == "Logistic Regression":
    cm = confusion_matrix(y_test, y_pred_lr)
else:
    cm = confusion_matrix(y_test, y_pred_nb)

print("\n                  Tahmin")
print("                YOK  VAR")
print(f"Gerçek YOK  [{cm[0][0]:3d}] [{cm[0][1]:3d}]")
print(f"       VAR  [{cm[1][0]:3d}] [{cm[1][1]:3d}]")

print("\n📝 Açıklama:")
print(f"  ✅ Doğru Tahmin (Feedback YOK): {cm[0][0]} adet")
print(f"  ✅ Doğru Tahmin (Feedback VAR): {cm[1][1]} adet")
print(f"  ❌ Yanlış Tahmin (YOK dedi ama VARmış): {cm[0][1]} adet")
print(f"  ❌ Yanlış Tahmin (VAR dedi ama YOKmuş): {cm[1][0]} adet")


# 8. Modeli kaydedelim
print("\n💾 Model dosyalara kaydediliyor...")
with open('models/vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)
    
with open('models/model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

print("✅ Model başarıyla kaydedildi!")
print("  📁 models/vectorizer.pkl")
print("  📁 models/model.pkl")


# 9. Örnek tahminler yapalım
print("\n" + "="*70)
print("ÖRNEK TAHMİNLER")
print("="*70)

test_yorumlar = [
    "Harika bir ürün çok beğendim",
    "Güzel ama fiyatı pahalı",
    "Mükemmel hızlı teslimat",
    "Kaliteli ancak renk seçeneği az",
    "Süper oyun kesinlikle tavsiye ederim",
    "İyi ürün fakat kargo geç geldi"
]

for i, yorum in enumerate(test_yorumlar, 1):
    yorum_vec = vectorizer.transform([yorum])
    tahmin = best_model.predict(yorum_vec)[0]
    olasilik = best_model.predict_proba(yorum_vec)[0]
    
    print(f"\n{i}. Yorum: \"{yorum}\"")
    if tahmin == 1:
        print(f"   ✅ TAHMİN: FEEDBACK VAR (Güven: {olasilik[1]:.1%})")
    else:
        print(f"   ❌ TAHMİN: Feedback YOK (Güven: {olasilik[0]:.1%})")

print("\n" + "="*70)
print("MODEL EĞİTİMİ TAMAMLANDI! 🎉")
print("="*70)
print("\nŞimdi tahmin kodunu çalıştırabilirsiniz!")