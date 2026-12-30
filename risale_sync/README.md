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

Sentetik işler için Drive geri yüklemesi ve rapor üretimi aşağıda açıklanmıştır. Gerçek model, uzun ses pencereleri, dağıtık eşzamanlama ve zamanlanmış görev bağlantısı sonraki aşamalardır. [Otonom görev](OTONOM_GOREV.md) bu ayrımı ve kabul testlerini tanımlar. Bu belgeleri okumak canlı işlem başlatmaz.

## Sıfır CU ile sentetik denetleyici

Depo kökündeki bağımlılıklara ek olarak bu klasörün requirements.txt dosyasını sanal ortama kurun. Linux PDF çıktısı için DejaVu Sans gerekir. Özel çalışma dizinlerini depo dışında tutun. Komutlar bu klasörden çalışır.

```sh
python -B worker.py self-test
python -B worker.py plan
python -B -m unittest discover
```

Drive işlemleri yalnızca özel süreçte sağlanan RISALE_SYNC_EMAIL ve RISALE_SYNC_FOLDER hedefleriyle, pilot/auth.py içindeki Drive kimliğiyle yapılır. Kurulumu bir kez tek kurucuyla çalıştırın. İlk kurulumdan sonra yalnızca --verify kullanın.

```sh
python -B drive_hazirla.py --apply
python -B drive_hazirla.py --verify
python -B worker.py tick --drive --steps 1
python -B worker.py tick --drive
python -B worker.py status --drive
```

- --drive olmadan plan görüntülenir. status salt okunurdur. report tamamlanan kampanyada eksik raporları tamamlar. pause, resume ve stop aynı --drive seçeneğini kullanır. stop kalıcıdır. resume son tarihi uzatmaz. İlk çağrıdan 24 saat sonra tick işlem yapmaz.
- Tek çağrı için `python -B worker.py tick --drive` kullanın. Bu komut kendiliğinden zamanlama oluşturmaz. Aynı anda yalnız bir işçi çalıştırın. Yerel kilit makineler arasında çalışmaz. Dağıtık kilit ve yetki olmadan ücretli iş başlatılmaz. Bu sürümde Colab çağrısı yoktur.
- Her başlangıç ve bitişte iş durumu ile tamamlanmış çıktılar SHA-256 zincirine eklenir. Bir sonraki çağrı yeni bir geçici dizinde zinciri okur. Bozuk veya çelişkili kayıt elle inceleme gerektirir. Aynı adla farklı içerik bulunursa üzerine yazılmaz. Duraklatma komutları sıralı kontrol dosyalarıdır. Raporlar ilk doğrulanmış sürümü korur. Zaman ölçümleri yalnız rapor anına kadar son süreci kapsar.
- Eşikler öneridir. Gerçek kabul, insan referansı, fiziksel cihaz ve uzun ses işlemesi bu sentetik akışla doğrulanmaz. Gerçek veri sırası Türkçe ↔ İngilizce ve Türkçe ↔ Almanca, sonra her sesin kendi dilindeki baskısı ve en son iki ekrandır.

## Yerel ZIP kontrolü

Aşağıdaki komut yalnız yerel dosyaları okur. Çıktı dizinini depo dışında seçin.

```sh
umask 077
python -B preflight.py --common /yerel/RisaleAI_Colab_Ortak_Veriler.zip \
  --text /yerel/RisaleAI_Colab_Metin.zip --audio /yerel/RisaleAI_Colab_Ses.zip \
  > /yerel/on-kontrol.json
```

manifest.json içindeki files kayıtları ve audio.jsonl satırları okunur. path manifestoya göre yereldir. bytes ve sha256 arşiv içindeki dosyadan denetlenir. publication, edition_id, section, language, basis ve ISO tarihli expires zorunludur. Ses için reader ve audio_source gerekir. permissions altında local, cloud, download, derivatives, training ve redistribution ayrı mantıksal alanlardır. authorized ve cloud_authorized kaynak bayrakları korunur. URL içeren dış sesler indirilmez. Eksik veya farklı şema incelemeye bırakılır.

READY_FOR_REVIEW yalnızca yerel ön kontrolü geçen kayıt sayısıdır. İzin dayanağı ve özetin güvenilirliği ayrıca doğrulanır. gate fonksiyonu bağımsız kampanya onayı, kaynak uygunluğu, açık hızlandırıcı seçimi, tek işçi ve pozitif süre ile CU sınırlarını inceler. Hiçbir sonucu otomatik tahsis başlatmaz.
