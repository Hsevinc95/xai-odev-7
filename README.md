# Cleveland Gradient Boosting açıklamalarının değerlendirilmesi

Teslim için hazırlanan bu Git deposu akıl sağlığı, sadakat, kararlılık ve yöntemler arası uyuşma deneylerini içerir. Deneyler önceki çalışmanın kayıtlı Gradient Boosting modeli ve aynı eğitim/test bölünmesiyle yapılır.

## Çalıştırma

Python 3.12 ile, depo kökünde:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python deney.py --out yeniden-uretilen
```

macOS/Linux'ta çalıştırılabilir dosya yolu `.venv/bin/python` olur. `--out` yazılmazsa çıktılar `results/` dizinine kaydedilir. Modelin önceki çalışmadaki eğitim/test ROC AUC değerlerini ve TreeSHAP katkılarının log-odds toplamını doğrulayan kontroller çalıştırmanın parçasıdır.

## Deney düzeni

| Eksen | Deney ve kontroller |
| --- | --- |
| Akıl sağlığı | Son aşamadan başlayarak 26, 51, 77 ve 102 ağacın yaprak tahmin değerlerini ağaç içinde kümülatif karıştırma. Ayrı bir kolda eğitim etiketlerini permüte ederek aynı model ayarlarıyla yeniden eğitim. Her kol için 10 tekrar. TreeSHAP ve LIME, sabit merkeze uzaklık ve bağımsız rastgele sıralarla karşılaştırılır. |
| Sadakat | 61 test kaydında k=0–13 için silme ve ekleme. Sürekli değerler için medyan, kategoriler için mod veya 16 sabit eğitim kaydının değerleri kullanılır. İkinci dolguda önce tahminler ortalanır. Ölçüt orijinal pozitif sınıf olasılığına mutlak uzaklık eğrisinin alanıdır. Dolgu bazında yöntem sıralaması birey düzeyinde Kendall τ-b ile karşılaştırılır. |
| Kararlılık | Kategorileri sabit tutup sürekli öznitelikleri her kayıt için 30 kez küçük miktarlarda değiştir. Sınıf aynı ve olasılık değişimi en fazla 0,02 ise açıklama benzerliğini ölç. Tüm önerilerde ve kabul edilenlerde tahmin farkı ayrıca raporlanır. |
| Uyuşma | Her yöntem çifti için ilk-1 eşitliği, ilk-3 kesişiminin üçe oranı ve Kendall τ-b. Hipotez deneyinin çifti tohumlu 30 kayıtla seçilir, sınama 31 ayrı kayıtta yapılır. |

Yerel sıralamalar mutlak TreeSHAP katkılarını ve mutlak LIME katsayılarını kullanır. Küresel permütasyon sırası, eğitim bölümündeki ortalama ROC AUC düşüşüne dayanır (30 permütasyon). Merkeze uzaklık, sürekli değerler için eğitim standart sapmasıyla ölçeklenmiş mutlak medyan farkı, kategoriler için moddan farklılık göstergesidir. Kendall τ-b eşitlikleri korur. İlk-k ve eğri hesaplarında eşitlikler ortak, sabit tohumlu öznitelik önceliğiyle çözülür. Sabit vektörler için tanımsız τ değerleri boş bırakılır ve her özet geçerli gözlem sayısını verir.

`results/` özet CSV'leri, tekrar/gözlem düzeyindeki CSV'leri ve sadakat grafiğini içerir. Standart sapmalar örnek standart sapmasıdır. Tekrarlı ölçümler bağımsız birer hasta sayılmaz. Sadakat özetlerinde rastgele sıra tekrarları önce test kaydı içinde ortalanır.

## Veri ve kaynaklar

Kayıtlı proje dosyaları, Cleveland alt kümesinin önceki ödevdeki ikili hedefe dönüştürülmüş, eksik değerleri medyanla tamamlanmış ve tabakalı 242/61 bölünmüş kopyasıdır. Bu eski imputasyon, bölme öncesinde yapılmıştır. Kaynak: Janosi, A., Steinbrunn, W., Pfisterer, M. ve Detrano, R. (1989). [Heart Disease](https://doi.org/10.24432/C52P4X). UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- Adebayo vd. (2018). [Sanity Checks for Saliency Maps](https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html).
- Lundberg vd. (2020). [From local explanations to global understanding with explainable AI for trees](https://doi.org/10.1038/s42256-019-0138-9).
- Ribeiro, Singh ve Guestrin (2016). [“Why Should I Trust You?”](https://arxiv.org/abs/1602.04938).
