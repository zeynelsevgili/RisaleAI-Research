# RisaleAI • Dil ve ses eşleştirme

Bu klasör mevcut araştırma deposunun köküne eklenir. İçerik olarak Python motorları, bağımlılık listeleri, örnek yapılandırmalar, bağımsız sentetik örnek üreticisi ve testler bulunur. Kaynak kitaplar, kayıtlar, anahtarlar, okuyucu listeleri, embedding verisi ve gerçek deney çıktıları burada tutulmaz.

## Başlangıç

Python 3.11 veya 3.12 ile NumPy 1.26–2.x kullanın. Depo kökünde etkin sanal ortamdan aşağıdaki komutları çalıştırın. İş dizinleri Git dışında olmalıdır.

```bash
cd risale_sync
python -B baslat.py --flow
python -B -m unittest -v test_olcum test_otonom test_drive
python -B drive_hazirla.py
```

İsteğe bağlı yerel test için aynı iş dizinini iki kez kullanın.

```bash
D="$(mktemp -d)"
python -B baslat.py --flow --out "$D/girdi"
python -B otonom.py --work "$D/kuyruk" --steps 1
python -B otonom.py --work "$D/kuyruk"
python -B otonom.py --work "$D/kuyruk"
```

İlk adım sonrası PENDING beklenir. Dört görev bittiğinde FIXTURE_COMPLETE görülür. Son çağrıda tamamlanmış işlerin deneme sayıları sabit kalmalıdır. Hazır durum yalnızca sentetik test akışını ifade eder. Web bağlantısı gerektirmez. Bu örnekteki metin vektörleri elle kurulmuş, zamanlar üretilmiştir. Anlam doğruluğu, ses tanıma ve fiziksel Android başarısı ölçülmez.

## Bileşenler

- baslat.py, üç bağımsız ve küçük girdi üretir. Aynı adla farklı içerik varsa durur.
- olcum.py, yanıtsız örnekleri ve eksik kelimeleri paydada korur. Bilinmeyen değerleri null döndürür.
- otonom.py, tek bilgisayarda süreç kilidi, girdilere bağlı iş kimliği, aşama bağımlılıkları, atomik durum kaydı, kesinti sonrası devam ve hata sınırı uygular. RETRY alan işler için zamanı gelince yeni çağrı gerekir. Yerel kilit birden fazla uzak işçiyi kilitlemez.
- drive_hazirla.py hiçbir parametre verilmezse yalnızca plan gösterir. Açıkça izin verilmiş --apply modunda mevcut pilot/auth.py ile çalışır. RISALE_SYNC_EMAIL ve RISALE_SYNC_FOLDER hedefi özel oturumda sağlanır. Üç örnek dosyayla sınırlıdır. Dosya üzerine yazma, silme ve paylaşma API’si kullanmaz. İsim çakışmasında durur. Aynı anda tek kurucu çalıştırılır.
- RisaleAI_Colab_ProPlus altında iki motorun 15 kaynak modülü, iki bağımlılık listesi ve iki başlangıç ayarı bulunur. Metin pilot kimlikleri çıkarıldı, ses işleri boştur. Tam eski PILOT komutları bu seçkide orijinal arşiv girdilerine sahip değildir. Bunları burada çalıştırmak yerine yeni kapsamlı görevde bağımsız bir giriş uyarlayıcısı kullanılır. Kaynak paketleri hazırlayan, başka modüllerin üzerine yazabilen prepare_pilot.py yalnız yerel arşivdedir.

Gerçek model, uzun ses pencereleri, dağıtık eşzamanlama, Drive’dan geri yükleme, dinamik rapor üretimi ve zamanlanmış görev bağlantısı geliştirme kapsamındadır. [Otonom görev](OTONOM_GOREV.md) bu ayrımı ve kabul testlerini tanımlar. Bu belgeleri okumak canlı işlem başlatmaz.
