import torch
import numpy as np
from transformers import BertTokenizer, BertForSequenceClassification
import warnings
warnings.filterwarnings('ignore')

print("🤖 BERT Modeli yükleniyor, lütfen bekleyin... (Bu birkaç saniye sürebilir)")

# ─── 1. MODEL VE TOKENIZER YÜKLEME ──────────────────────────────────────────
MODEL_YOLU = 'models/bert_feedback'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

try:
    # Eğittiğimiz modeli ve tokenizer'ı klasörden çekiyoruz
    tokenizer = BertTokenizer.from_pretrained(MODEL_YOLU)
    model = BertForSequenceClassification.from_pretrained(MODEL_YOLU)
    model.to(device)
    model.eval()  # Modeli "Eğitim" modundan "Test/Tahmin" moduna alıyoruz
    print("✅ Model başarıyla yüklendi!")
except Exception as e:
    print(f"\n❌ Model yüklenirken hata oluştu: {e}")
    print("Eğitilmiş modelin 'models/bert_feedback' klasöründe olduğundan emin olun.")
    exit()

MAX_LEN = 128

# ─── 2. TAHMİN (PREDICTION) FONKSİYONU ──────────────────────────────────────
def predict_feedback(yorum):
    # Kullanıcının girdiği metni BERT'in anlayacağı sayılara (token) çevir
    encoding = tokenizer(
        yorum,
        max_length=MAX_LEN,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    # Gradyan hesaplamasını kapat (Sadece tahmin yapacağımız için bilgisayarı yormasın)
    with torch.no_grad():
        cikti = model(input_ids=input_ids, attention_mask=attention_mask)
        # Çıktıları 0 ile 1 arasında olasılıklara dönüştür
        probs = torch.softmax(cikti.logits, dim=1).cpu().numpy()[0]
        tahmin = int(np.argmax(probs))
        
    return tahmin, probs[0], probs[1] # tahmin, YOK olasılığı, VAR olasılığı

# ─── 3. SUNUM İÇİN CANLI TEST EKRANI ────────────────────────────────────────
print("\n" + "=" * 60)
print("🚀 CANLI FEEDBACK TESPİT SİSTEMİNE HOŞ GELDİNİZ")
print("   Sistemden çıkmak için 'q' veya 'çıkış' yazın.")
print("=" * 60)

while True:
    kullanici_yorumu = input("\n📝 Test etmek için bir yorum yazın: ")
    
    if kullanici_yorumu.lower() in ['q', 'çıkış']:
        print("\nSistem kapatılıyor. Görüşmek üzere! 👋")
        break
        
    if not kullanici_yorumu.strip():
        print("Lütfen boş bir metin girmeyin.")
        continue
        
    # Tahmin fonksiyonunu çağır
    tahmin, prob_yok, prob_var = predict_feedback(kullanici_yorumu)
    
    # Sonuçları ekrana şık bir şekilde yazdır
    print("-" * 50)
    if tahmin == 1:
        print(f"🚨 SONUÇ: FEEDBACK VAR")
        print(f"   Model bu yorumda şikayet/öneri tespit etti. (Güven: %{prob_var*100:.1f})")
    else:
        print(f"✅ SONUÇ: FEEDBACK YOK")
        print(f"   Model bu yorumu standart/olumlu buldu. (Güven: %{prob_yok*100:.1f})")
    print("-" * 50)