PROJE ADI: AIGIS - Akıllı İş Güvenliği İzleme Sistemi
ÖĞRENCİ ADI: Alperen Alper, Oğuzhan Eken, Sadık Ahmet Erdoğan, Mücahid Çambel
DERS: Bitirme Projesi

-------------------------------------------------------------------------
PROJE HAKKINDA
-------------------------------------------------------------------------
Bu proje, iş güvenliği ekipmanlarının (baret, yelek vb.) kullanımını 
YOLOv8 tabanlı yapay zeka modeli ile tespit eden ve sonuçları web 
arayüzünde gösteren bir sistemdir.

-------------------------------------------------------------------------
GEREKSİNİMLER (PREREQUISITES)
-------------------------------------------------------------------------
- Python 3.9 veya daha yeni bir sürüm
- İnternet bağlantısı (kütüphanelerin yüklenmesi için)
- Web Kamerası 

-------------------------------------------------------------------------
KURULUM ADIMLARI (INSTALLATION)
-------------------------------------------------------------------------
Projeyi çalıştırmadan önce gerekli kütüphanelerin yüklenmesi gerekmektedir.
Terminali proje klasöründe açarak aşağıdaki adımları izleyebilirsiniz:

1. (Opsiyonel ama Önerilen) Sanal Ortam Kurulumu:
   python -m venv venv
   
   # Windows için aktifleştirme:
   venv\Scripts\activate
   
   # Mac/Linux için aktifleştirme:
   source venv/bin/activate

2. Kütüphanelerin Yüklenmesi:
   Aşağıdaki komut ile gerekli tüm paketleri (Ultralytics, Flask vb.) yükleyin:
   
   pip install -r requirements.txt

-------------------------------------------------------------------------
ÇALIŞTIRMA (HOW TO RUN)
-------------------------------------------------------------------------
1. Kurulum tamamlandıktan sonra uygulamayı başlatmak için terminale şu komutu yazın:

   python app.py

2. Terminalde "Running on http://127.0.0.1:5000" benzeri bir yazı gördüğünüzde;
   tarayıcınızdan bu adrese giderek arayüzü görüntüleyebilirsiniz.

-------------------------------------------------------------------------
NOTLAR
-------------------------------------------------------------------------
- Eğitilmiş model dosyası (best.pt) ana dizinde bulunmaktadır.
- Eğer kamera açılmazsa, kod içerisindeki kamera kaynağının (0 veya 1) 
  doğru seçildiğinden emin olun.