from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.common.by import By
import pandas as pd
import time

print("🤖 Tarayıcı başlatılıyor...")

service = Service(ChromeDriverManager().install())
driver = webdriver.Chrome(service=service)

# Hedef URL
url = "https://www.trendyol.com/suled/bluetooth-kulaklik-i12-ios-android-popup-baglantili-dokunmatik-p-792165329/yorumlar?boutiqueId=61&merchantId=781567" 
driver.get(url)

# Sayfayı tam ekran yapalım
driver.maximize_window()

print("Sayfa yüklendi, sitenin oturması bekleniyor...")
time.sleep(5) 

print("Tüm yorumları yüklemek için sayfa sonuna kadar kaydırılıyor. Bu işlem yorum sayısına göre biraz sürebilir...")

# KRİTİK ADIM: Dinamik Kaydırma (Sonsuz Scroll) Mantığı
last_height = driver.execute_script("return document.body.scrollHeight")

while True:
    # Sayfayı en aşağıya kaydır
    driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
    
    # Yeni yorumların yüklenmesi için bekle (İnternet hızına göre bu sayıyı 3 veya 4 yapabilirsin)
    time.sleep(3)
    
    # Sayfa aşağı kaydıktan sonra yeni yüksekliği hesapla
    new_height = driver.execute_script("return document.body.scrollHeight")
    
    # Eğer yeni yükseklik eski yüksekliğe eşitse, sayfanın en dibine gelmişiz (başka yorum yok) demektir
    if new_height == last_height:
        print("Sayfanın sonuna ulaşıldı, tüm yorumlar yüklendi!")
        break
        
    last_height = new_height

# Yorumları topla
print("Yorumlar metin olarak çekiliyor...")
yorum_elementleri = driver.find_elements(By.CSS_SELECTOR, "span.review-comment")

toplanan_yorumlar = []

for element in yorum_elementleri:
    metin = element.text.strip()
    if metin: # Boş satırları atla
        # Başlangıçta hepsine 0 atıyoruz, sonra otomatik/manuel etiketleme ile düzelteceğiz
        toplanan_yorumlar.append({"yorum": metin, "feedback_var": 0})

print(f"✅ Toplam {len(toplanan_yorumlar)} yorum başarıyla çekildi!")

driver.quit()

# Verileri kaydet
df = pd.DataFrame(toplanan_yorumlar)
df.to_csv('data/selenium_veriler.csv', index=False, encoding='utf-8-sig')

print("💾 Veriler 'data/selenium_veriler.csv' dosyasına kaydedildi.")