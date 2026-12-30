# RisaleAI-Research çalışma talimatları

## Kimlikler ve ağ

- Colab için yalnızca `ALKUMRU_GOOGLE_CREDENTIALS_B64` içindeki `colab` alanını kullan. ADC kaydını bellekte yükle. Public API ve MCP çağrılarında kota projesi `risaleai-research` olmalı. `pilot/auth.py` bunu Google Auth üzerinden uygular.
- Yalnızca Drive çağrılarında `RISALEAI_DRIVE_OAUTH_B64` kullan. Özel `RisaleAI_Codex_Pilot` klasörünün kimliği Git dışında tutulan `.pilot-folder` dosyasındadır. Dosya yoksa aynı adla tek klasör aranır. Bu bilgileri kullanıcıdan yeniden isteme. Bir kimlik eksikse diğerine geçme.
- Kimlikleri, ham yanıtları, istek başlıklarını ve bağlantı URL’lerini kaydetme. HTTP ve WebSocket hata ayıklama günlüklerini açma. Kasa, OAuth kapsamları, proxy ve ağ ayarlarını değiştirme.
- Her yeni runtime için Public API bağlantı kaydını yeniden al. `*.prod.r.colab.dev` izniyle HTTPS ve WSS 443 doğrulandı. Tanılama çıktısında yalnızca hostname ve port kullan.

## Yerel test ve canlı pilot

Proje kökünde Linux, Python 3.12, curl ve `requirements.txt` bağımlılıklarını kullan. Mevcut sanal ortamda çevrimdışı testleri şu komutla çalıştır.

```sh
.venv/bin/python -m unittest
```

Canlı komut bir ücretli kaynak açabilir ve Drive'a bir dosya ekler. Yalnızca kullanıcı yeni bir canlı deneme istediğinde ve oturum bütçesi uygunsa çalıştır. Pilot 03 oturum hakkı kullanıldı.

```sh
.venv/bin/python -u -m pilot.run
```

- Komutu ana iş parçacığında bir kez çalıştır. Bir standart CPU, 115 saniye çalışma kesmesi ve kapatma dahil 180 saniyeden kısa yerel süre sınırı kullanılır. GPU veya TPU seçilmez. Yalnızca sentetik veri kullanılır.
- Public API ile oluşturulan benzersiz runtime `finally` içinde silinir. Listede kaybolduğunu doğrula. Kapanış doğrulanamazsa yeni runtime açmadan önce durumu incele. Başka oturumlara müdahale etme. CU farkı anlık bakiye ölçümüdür.
- Jupyter üzerinden dosya PUT ve GET, WebSocket ile Python ve MCP üzerinden ayrı bir Python çalıştırması doğrulandı. MCP JSON ve SSE kabul eder. Bildirimleri atla, isteğe ait nihai yanıtı doğrula. Yürütmeyi otomatik tekrarlama. Her yeni hesap için benzersiz executionId kullan.
- Pilot 03 sırasında ayrı MCP delete_session çağrısında parametre çakışması oldu. Düzeltme yerel testten ve Pilot 04 canlı kontrolünden geçti. Üst runtime silindi ve listede sıfır runtime görüldü.
- Yerel doğrulayıcı tüm matrisin beklenen baytlarını tam sayı aritmetiğiyle hesaplar ve SHA-256 özetini karşılaştırır. Doğrulanmış MCP sonuç dosyası, o yoksa doğrulanmış Jupyter dosyası özel klasöre yeni adla eklenir ve geri okunur. Mevcut dosyaları veya paylaşımı değiştirme. Kısmi başarıda bile dosya oluşabilir. Yeni denemeden önce çıktıyı incele.

## Pilot 04 ve T4 seçimi

Pilot 04 tamamlandı. Standart T4 üzerinde gerçek CUDA hesaplaması ve MCP delete_session çağrısı doğrulandı. list_sessions boş döndü ve Public API kapanışı doğruladı. Bu denemenin tek tahsis hakkı kullanıldı.

Varsayılan `pilot.run` CPU kullanır. Yalnızca yeni bir T4 denemesi açıkça istendiğinde `.venv/bin/python -u -m pilot.t4 --accelerator T4` komutunu bir kez kullan. Başka hızlandırıcıya geçiş yoktur. Ana iş parçacığında çalıştır. Hesap genelindeki CU farkı, anlık hız ve süre izlenir. Bir CU hedefi için erken durdurma payı ayrılır. Sağlayıcının gecikmeli faturalandırması nedeniyle kesin maliyet garantisi yoktur.

`pilot/vector_job.py` Colab çekirdeğinde çalışır. NumPy, PyTorch, psutil ve nvidia-smi uzak ortamdan gelir. Model indirilmez. Test, normalize edilmiş sentetik vektörlerle tam eşleşme hızını ölçer. Kalite değerlendirmesi için ayrı bir veri kümesi gerekir.

Her çalışmanın JSON dosyası Git dışında tutulan `results` dizinine yazılır. CPU veya GPU ayırmadan rapor oluşturmak için `.venv/bin/python -m pilot.report <çalışmanın-json-dosyası>` kullan. İzinli özel Drive yüklemesinde bir kez `--upload` ekle. Üç dosya da yeniden indirilerek bayt düzeyinde doğrulanır. Aynı yüklemeyi tekrarlamak aynı isimli kopyalar oluşturabilir.
