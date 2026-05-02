"""
BERT Fine-Tuning ile Feedback Tespiti
Model: dbmdz/bert-base-turkish-cased (Türkçe BERT)
Görev: Binary Classification (Feedback VAR=1 / Feedback YOK=0)
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification, get_scheduler
from torch.optim import AdamW
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# ─── ADIM 0: GPU var mı kontrol et ───────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 65)
print("BERT FINE-TUNING — FEEDBACK TESPİT MODELİ")
print("=" * 65)
print(f"\n🖥️  Kullanılan cihaz: {device}")
if device.type == "cuda":
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
else:
    print("   ⚠️  GPU bulunamadı, CPU ile devam ediliyor (yavaş olabilir)")


# ─── ADIM 1: Veriyi yükle ────────────────────────────────────────────────────
# ─── ADIM 1: Veriyi yükle ────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("ADIM 1 — VERİ YÜKLEME")
print("─" * 65)

train_df = pd.read_csv('data/train.csv', encoding='utf-8')
test_df  = pd.read_csv('data/test.csv',  encoding='utf-8')

# Boş satırları temizle
train_df = train_df.dropna(subset=['yorum', 'feedback_var'])
test_df  = test_df.dropna(subset=['yorum', 'feedback_var'])

# 🚀 YENİ EKLENEN KISIM: Araya karışmış metinleri otomatik temizle
# Sadece sayıya çevrilebilenleri tutar, çevrilemeyen "feedback_var" gibi metinleri silinmek üzere NaN yapar
train_df['feedback_var'] = pd.to_numeric(train_df['feedback_var'], errors='coerce')
test_df['feedback_var']  = pd.to_numeric(test_df['feedback_var'], errors='coerce')

# NaN olarak işaretlenen o bozuk satırları veri setinden tamamen at
train_df = train_df.dropna(subset=['feedback_var'])
test_df  = test_df.dropna(subset=['feedback_var'])

# Artık her şeyin tam sayı (int) olduğundan kesinlikle eminiz
train_df['feedback_var'] = train_df['feedback_var'].astype(int)
test_df['feedback_var']  = test_df['feedback_var'].astype(int)

print(f"✅ Eğitim seti : {len(train_df)} örnek")
print(f"✅ Test seti   : {len(test_df)} örnek")
print(f"\nSınıf dağılımı (eğitim):")
print(f"  Feedback YOK (0): {(train_df['feedback_var']==0).sum()} adet")
print(f"  Feedback VAR (1): {(train_df['feedback_var']==1).sum()} adet")

# ─── ADIM 2: Tokenizer yükle ──────────────────────────────────────────────────
print("\n" + "─" * 65)
print("ADIM 2 — TOKENIZER YÜKLEME")
print("─" * 65)
print("📥 Türkçe BERT tokenizer indiriliyor...")
print("   Model: dbmdz/bert-base-turkish-cased")

MODEL_ADI = "dbmdz/bert-base-turkish-cased"
tokenizer = BertTokenizer.from_pretrained(MODEL_ADI)

print("✅ Tokenizer hazır!")

# Tokenizer'ın ne yaptığını göster
ornek = "Ürün güzel ama kargo çok geç geldi"
tokenize_edilmis = tokenizer.tokenize(ornek)
print(f"\n📝 Örnek tokenizasyon:")
print(f"   Girdi : '{ornek}'")
print(f"   Çıktı : {tokenize_edilmis}")
print(f"   Token sayısı: {len(tokenize_edilmis)}")


# ─── ADIM 3: Dataset sınıfı ───────────────────────────────────────────────────
print("\n" + "─" * 65)
print("ADIM 3 — DATASET HAZIRLAMA")
print("─" * 65)

MAX_LEN = 128  # BERT için maksimum token uzunluğu

class FeedbackDataset(Dataset):
    """
    PyTorch Dataset sınıfı.
    Her yorum için BERT'in beklediği formatta veri üretir:
      - input_ids     : Token ID'leri
      - attention_mask: Gerçek token mu, padding mi?
      - labels        : 0 veya 1
    """
    def __init__(self, yorumlar, etiketler, tokenizer, max_len):
        self.yorumlar  = list(yorumlar)
        self.etiketler = list(etiketler)
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.yorumlar)

    def __getitem__(self, idx):
        yorum  = str(self.yorumlar[idx])
        etiket = int(self.etiketler[idx])

        encoding = self.tokenizer(
            yorum,
            max_length=self.max_len,
            padding='max_length',   # Kısa yorumları doldur
            truncation=True,        # Uzun yorumları kes
            return_tensors='pt'     # PyTorch tensörü olarak döndür
        )

        return {
            'input_ids'     : encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels'        : torch.tensor(etiket, dtype=torch.long)
        }

# Dataset nesnelerini oluştur
train_dataset = FeedbackDataset(
    train_df['yorum'], train_df['feedback_var'], tokenizer, MAX_LEN
)
test_dataset = FeedbackDataset(
    test_df['yorum'], test_df['feedback_var'], tokenizer, MAX_LEN
)

# DataLoader — batch'ler halinde veri sağlar
BATCH_SIZE = 16

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

print(f"✅ Train Dataset: {len(train_dataset)} örnek → {len(train_loader)} batch")
print(f"✅ Test  Dataset: {len(test_dataset)} örnek → {len(test_loader)} batch")
print(f"   Batch boyutu : {BATCH_SIZE}")
print(f"   Max token    : {MAX_LEN}")


# ─── ADIM 4: BERT modelini yükle ──────────────────────────────────────────────
print("\n" + "─" * 65)
print("ADIM 4 — BERT MODELİ YÜKLEME")
print("─" * 65)
print("📥 Türkçe BERT modeli indiriliyor...")
print("   (İlk indirmede birkaç dakika sürebilir)")

model = BertForSequenceClassification.from_pretrained(
    MODEL_ADI,
    num_labels=2  # İkili sınıflandırma: 0 veya 1
)
model = model.to(device)

# Model parametre sayısını hesapla
toplam_param = sum(p.numel() for p in model.parameters())
egitilecek   = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n✅ Model yüklendi!")
print(f"   Toplam parametre     : {toplam_param:,}")
print(f"   Eğitilecek parametre : {egitilecek:,}")
print(f"\n💡 BERT mimarisi:")
print(f"   • 12 Transformer katmanı")
print(f"   • 12 Attention head (her katmanda)")
print(f"   • 768 boyutlu gizli katman")
print(f"   • + 2 çıktılı classification head (bizim eklediğimiz)")


# ─── ADIM 5: Optimizer ve Scheduler ──────────────────────────────────────────
print("\n" + "─" * 65)
print("ADIM 5 — OPTİMİZER VE SCHEDULER AYARI")
print("─" * 65)

EPOCHS    = 3      # Kaç epoch eğiteceğiz
LR        = 2e-5   # Learning rate (BERT için standart değer)

optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)

# Linear warmup + decay scheduler
num_training_steps  = EPOCHS * len(train_loader)
num_warmup_steps    = num_training_steps // 10  # %10 warmup

scheduler = get_scheduler(
    "linear",
    optimizer=optimizer,
    num_warmup_steps=num_warmup_steps,
    num_training_steps=num_training_steps
)

print(f"✅ Optimizer  : AdamW  (lr={LR}, weight_decay=0.01)")
print(f"✅ Scheduler  : Linear Warmup + Decay")
print(f"   Toplam adım    : {num_training_steps}")
print(f"   Warmup adımı   : {num_warmup_steps}")
print(f"   Epoch sayısı   : {EPOCHS}")


# ─── ADIM 6: Eğitim döngüsü ───────────────────────────────────────────────────
print("\n" + "─" * 65)
print("ADIM 6 — MODEL EĞİTİMİ")
print("─" * 65)

def epoch_egit(model, loader, optimizer, scheduler, device):
    """Tek bir epoch eğitimi yapar, ortalama loss döndürür."""
    model.train()
    toplam_loss = 0.0

    for batch_no, batch in enumerate(loader):
        input_ids      = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels         = batch['labels'].to(device)

        optimizer.zero_grad()

        cikti = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = cikti.loss
        toplam_loss += loss.item()

        loss.backward()               # Gradyanları hesapla
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # Gradient clipping
        optimizer.step()              # Ağırlıkları güncelle
        scheduler.step()              # Learning rate güncelle

        if (batch_no + 1) % 10 == 0:
            print(f"   Batch {batch_no+1}/{len(loader)}  —  Loss: {loss.item():.4f}")

    return toplam_loss / len(loader)


def epoch_degerlendir(model, loader, device):
    """Test seti üzerinde değerlendirme yapar."""
    model.eval()
    tum_tahminler = []
    tum_gercekler = []

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels         = batch['labels'].to(device)

            cikti    = model(input_ids=input_ids, attention_mask=attention_mask)
            logits   = cikti.logits
            tahminler = torch.argmax(logits, dim=1)

            tum_tahminler.extend(tahminler.cpu().numpy())
            tum_gercekler.extend(labels.cpu().numpy())

    return tum_gercekler, tum_tahminler


# Ana eğitim döngüsü
gecmis = {'train_loss': [], 'val_acc': []}

for epoch in range(1, EPOCHS + 1):
    print(f"\n{'='*65}")
    print(f"  EPOCH {epoch}/{EPOCHS}")
    print(f"{'='*65}")

    # Eğitim
    ort_loss = epoch_egit(model, train_loader, optimizer, scheduler, device)
    gecmis['train_loss'].append(ort_loss)
    print(f"\n  📉 Epoch {epoch} ortalama loss: {ort_loss:.4f}")

    # Değerlendirme
    gercekler, tahminler = epoch_degerlendir(model, test_loader, device)
    acc = accuracy_score(gercekler, tahminler)
    gecmis['val_acc'].append(acc)
    print(f"  📊 Test accuracy           : {acc:.2%}")


# ─── ADIM 7: Final değerlendirme ──────────────────────────────────────────────
print("\n" + "─" * 65)
print("ADIM 7 — FİNAL DEĞERLENDİRME")
print("─" * 65)

gercekler, tahminler = epoch_degerlendir(model, test_loader, device)

print("\n📊 Detaylı Sınıflandırma Raporu:")
print(classification_report(
    gercekler, tahminler,
    target_names=['Feedback YOK (0)', 'Feedback VAR (1)']
))

cm = confusion_matrix(gercekler, tahminler)
print("📈 Karışıklık Matrisi:")
print(f"\n                  Tahmin")
print(f"                YOK  VAR")
print(f"Gerçek YOK  [{cm[0][0]:3d}] [{cm[0][1]:3d}]")
print(f"       VAR  [{cm[1][0]:3d}] [{cm[1][1]:3d}]")

print(f"\n🏆 Final Accuracy: {accuracy_score(gercekler, tahminler):.2%}")


# ─── ADIM 8: Modeli kaydet ────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("ADIM 8 — MODELİ KAYDET")
print("─" * 65)

model.save_pretrained('models/bert_feedback')
tokenizer.save_pretrained('models/bert_feedback')

print("✅ Model kaydedildi → models/bert_feedback/")


# ─── ADIM 9: Tahmin fonksiyonu ────────────────────────────────────────────────
print("\n" + "─" * 65)
print("ADIM 9 — ÖRNEK TAHMİNLER")
print("─" * 65)

def feedback_tespit_et(yorum: str) -> dict:
    """Eğitilmiş BERT ile tek yorumu sınıflandır."""
    model.eval()
    encoding = tokenizer(
        yorum,
        max_length=MAX_LEN,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    input_ids      = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        cikti  = model(input_ids=input_ids, attention_mask=attention_mask)
        probs  = torch.softmax(cikti.logits, dim=1).cpu().numpy()[0]
        tahmin = int(np.argmax(probs))

    return {
        'yorum'         : yorum,
        'feedback_var_mi': bool(tahmin),
        'olasilik_yok'  : float(probs[0]),
        'olasilik_var'  : float(probs[1])
    }


test_yorumlar = [
    "Harika bir ürün çok beğendim",
    "Güzel ama fiyatı çok pahalı",
    "Mükemmel hızlı teslimat teşekkürler",
    "Kaliteli ancak renk seçeneği çok az",
    "Süper tavsiye ederim kesinlikle alın",
    "İyi ürün fakat kargo geç geldi"
]

for i, yorum in enumerate(test_yorumlar, 1):
    sonuc = feedback_tespit_et(yorum)
    emoji = "✅" if sonuc['feedback_var_mi'] else "❌"
    etiket = "FEEDBACK VAR" if sonuc['feedback_var_mi'] else "Feedback YOK"
    guven = sonuc['olasilik_var'] if sonuc['feedback_var_mi'] else sonuc['olasilik_yok']
    print(f"{i}. \"{yorum}\"")
    print(f"   {emoji} {etiket}  (güven: {guven:.1%})\n")

print("=" * 65)
print("BERT FINE-TUNING TAMAMLANDI! 🎉")
print("=" * 65)