# 🧠 Drosophila Tam Beyin Konnektomu — 3x3x3 Rubik Küp CFOP Çözücü & 3D Görselleştirici

[🇬🇧 English Documentation (README.md)](./README.md)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%2F%20CPU-ee4c2c?logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-GPU%20Hist-189fdd)
![Three.js](https://img.shields.io/badge/WebGL-Three.js%20r128-black?logo=three.js&logoColor=white)

Bu proje, gerçek *Drosophila melanogaster* (meyve sineği) Hemibrain konnektomunu kullanan **biyolojik rezervuar hesaplama (reservoir computing)** mimarisini, **XGBoost sezgisel (heuristic) modelleri** ve **Yığın Ağırlıklı A* Araması (BWAS)** ile birleştirerek 3x3x3 Rubik Küpü 6 aşamalı **CFOP** yöntemiyle çözer. Ayrıca hem Rubik Küpü hem de sinek beynindeki gerçek zamanlı nöron ateşlemelerini tarayıcınızda gösteren dahili bir **3D WebGL Görselleştirici** içerir.

---

## ✨ Öne Çıkan Özellikler

* **Biyolojik Rezervuar Motoru (GPU-CSR):** *Drosophila* konnektom grafını yükler, sinapsları filtreler (`weight >= 5`), `log1p` dönüşümü uygular ve spektral yarıçapı `0.95` değerine normalize eder. Küp durumları biyolojik giriş nöronlarına (`PN`, `ORN`, `LC`, `LPLC`, `VPN`) verilir ve 3 tekrarlı `tanh` adımının ardından en yüksek dereceli 512 çıkış/karar nöronundan (`DN`, `MBON`, `PFL`) okunur.
* **6 Aşamalı CFOP Hattı:**
  1. **Beyaz Artı (Cross)** (`0_Cross`)
  2. **F2L-1 – F2L-4** (`1_F2L_FR`, `2_F2L_FL`, `3_F2L_BR`, `4_F2L_BL`) — aşamaya özel hamle kısıtları ve F2L tetikleyici (trigger) veri üretimi ile.
  3. **Son Katman (OLL + PLL)** (`5_LastLay_qtm_v2`) — 19 kısa makroluk (Sune, AntiSune, Niklas, T-Perm, Ua/Ub-Perm vb.) aksiyon uzayı ve kesin QTM-Dijkstra mesafeleri ile.
* **Canlı Skor Kıyaslaması ve En İyiyi Koruma:** 6 adet `XGBRegressor` modelini eğitir; mevcut kayıtlı modeller varsa sabit test seti (`TEST_SEED = 12345`) üzerinde canlı kıyaslama yaparak her aşama için yalnızca en iyi $R^2$ ve MAE skoruna sahip modeli kaydeder.
* **İki Aşamalı Yedekli BWAS Çözücü:** Yüksek çözüm oranı için iki geçişli (birincil + yedek ağırlık/bütçe) BWAS araması ve ardından cebirsel QTM/HTM hamle sadeleştirici kullanır.
* **Etkileşimli 3D WebGL Görselleştirici:**
  * Yan yana 3D animasyonlu Rubik Küp ve 3D *Drosophila* beyni (~3.800 nöron ve ~1.600 sinaps).
  * **Dikkat Maskesi:** Beynin o an hangi küp etiketlerine odaklandığını vurgulayan görünüm modu.
  * **Dinamik Değişim / Mutlak Aktivasyon** modları ve bölge bazlı normalizasyon.
  * Canlı beyin bölgesi aktivite çubukları (Optik Lob, Anten Lobu, Mantar Cisimciği, Merkezi Kompleks, Motor Çıkış, Ara Nöronlar) ve en aktif 8 çıkış nöronu tablosu.
  * Özel WCA karıştırma girişi, sürekli otomatik çözüm modu, adım çubuğu ve hız kontrolü.

---

## 📋 Gereksinimler

### Python Kütüphaneleri
```bash
pip install numpy pandas scipy torch scikit-learn xgboost
```
> **Not:** Hızlı rezervuar hesaplaması ve eğitim için CUDA destekli NVIDIA GPU önerilir; GPU bulunmazsa kod otomatik olarak CPU modunda çalışır.

### Gerekli Konnektom Veri Seti
Aşağıdaki *Drosophila* Hemibrain CSV dosyalarını `dnmAlt.py` ile aynı klasöre yerleştirin:
1. `traced-total-connections.csv` (`bodyId_pre`, `bodyId_post`, `weight` sütunlarını içermelidir)
2. `traced-neurons.csv` (`bodyId`, `type` ve gerçek 3D soma koordinatları için opsiyonel `somaLocation` sütunlarını içermelidir)

*(Bu dosyalar Janelia FlyEM Hemibrain konnektom veri setinden temin edilebilir.)*

---

## 🚀 Kullanım

Terminalden betiği çalıştırın:
```bash
python dnmAlt.py
```

1. **Model Yükleme / Eğitim:**
   * İlk çalıştırmada giriş ağırlıkları (`W_in`) oluşturulur, veri setleri üretilir, 6 XGBoost modeli eğitilir ve `cfop_drosophila_models_v2/` klasörüne kaydedilir.
   * Sonraki çalıştırmalarda kayıtlı modelleri doğrudan kullanabilir (`e`) veya yeni adaylar eğitip yalnızca daha iyi skor verenlerin güncellenmesini sağlayabilirsiniz (`h`).

2. **Çalıştırma Modları:**
   ```text
   1) Terminal testi (20 / 100 küp)
   2) 3D Görselleştirici sunucusunu başlat (tarayıcıda aç) [Varsayılan]
   3) Önce terminal testi, ardından 3D Görselleştirici
   ```

3. **3D Görselleştirici Kontrolleri:**
   * Yerel sunucu `http://127.0.0.1:8765` adresinde başlar (port doluysa `8765–8774` arasını tarar) ve tarayıcınızda otomatik açılır.
   * **Kısayollar:** `Boşluk (Space)` (Oynat/Duraklat), `Sol/Sağ Ok` (Önceki/Sonraki hamle), Fare ile Sürükleme (Döndür), Tekerlek (Yakınlaştır).

---

## 🏗️ Proje Yapısı

```text
.
├── dnmAlt.py                     # Ana betik (Konnektom, CFOP, BWAS, HTTP/WebGL Sunucusu)
├── traced-total-connections.csv  # Hemibrain sinaps bağlantı verisi (kullanıcı tarafından sağlanır)
├── traced-neurons.csv            # Hemibrain nöron metaverisi (kullanıcı tarafından sağlanır)
└── cfop_drosophila_models_v2/    # Kayıtlı modeller için otomatik oluşturulan klasör
    ├── cfop_meta.npz             # Kayıtlı rezervuar giriş ağırlıkları (W_in)
    ├── cfop_scores.json          # Aşama bazlı en iyi R² ve MAE skorları
    └── 0_Cross.json ... 5_LastLay_qtm_v2.json
```