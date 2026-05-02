import pandas as pd

print("🤖 Otomatik etiketleme sistemi başlatılıyor...")

# Çektiğin ham veriyi oku
dosya_yolu = 'data/selenium_veriler.csv'
df = pd.read_csv(dosya_yolu)

# Şikayet, eleştiri veya öneri barındırma ihtimali yüksek olan anahtar kelimeler
# Kendi projenin ihtiyaçlarına göre bu listeyi istediğin gibi uzatabilirsin
anahtar_kelimeler = [
    "ama", "fakat", "ancak", "lakin", "rağmen",
    "kötü", "sorun", "bozuk", "hata", "çalışmıyor",
    "düzelt", "gelmeli", "yetersiz", "eksik", "eksi",
    "keşke", "olmamış", "geliştirilmeli", "berbat",
    "cızırtı", "kasıyor", "donuyor", "gecikme", "optimizasyon", 
    "ping", "fps", "pahalı","bozuldu", "uymadı", "kırık", "çalışmıyor"
]

def otomatik_puanla(yorum):
    # Yorumu küçük harfe çevir ki kelimeleri eşleştirmek kolay olsun
    yorum_kucuk = str(yorum).lower()
    
    # Kelimeleri tek tek kontrol et
    for kelime in anahtar_kelimeler:
        if kelime in yorum_kucuk:
            return 1  # Kelime bulunduysa "Feedback VAR" olarak işaretle
            
    return 0  # Hiçbir kelime bulunamadıysa "Feedback YOK" olarak bırak

print("🔍 Yorumlar analiz ediliyor...")

# Fonksiyonu tüm yorumlara uygula
df['feedback_var'] = df['yorum'].apply(otomatik_puanla)

# İstatistikleri hesapla
toplam_yorum = len(df)
feedback_sayisi = df['feedback_var'].sum()
siradan_yorum_sayisi = toplam_yorum - feedback_sayisi

print("\n" + "="*50)
print("📊 ETİKETLEME RAPORU")
print("="*50)
print(f"Toplam incelenen yorum : {toplam_yorum}")
print(f"Feedback (1) yapılanlar : {feedback_sayisi}")
print(f"Sıradan (0) bırakılanlar: {siradan_yorum_sayisi}")
print("="*50)

# Orijinal dosyayı bozmamak için yeni bir isimle kaydediyoruz
yeni_dosya = 'data/selenium_veriler_etiketli.csv'
df.to_csv(yeni_dosya, index=False, encoding='utf-8-sig')

print(f"\n💾 İşlem tamam! Etiketlenmiş yeni verileriniz '{yeni_dosya}' dosyasına kaydedildi.")