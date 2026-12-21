# Deney Günlüğü

Her deneyden sonra buraya kısa bir not yaz. Raporun hammaddesi bu notlar olacak.

---

## D1 – Baseline (merkezi eğitim)

- **Tarih:** 3 Kasım 2026
- **Ne yaptım:** Tıp + finans sorularının hepsiyle (2000 soru), federe olmadan, tek makinede LoRA eğitimi
- **Ayarlar:** r=8, öğrenme oranı 2e-4, etkili batch 4, 1 epoch (500 adım)
- **Sonuç:**
  - Tıp doğruluk: önce %37,0 → sonra %37,5
  - Finans doğruluk: önce %58,0 → sonra %75,5
  - Süre: 3,8 dakika (NVIDIA RTX 4050)
  - LoRA boyutu: 2,16 MB

### Bu kısmı SEN dolduracaksın (sadece ___ yerlerini doldur)

- **Örnek sorularda ne değişti?** (results/baseline_cevaplar.md dosyasındaki ✓ işaretlerini say)
  - 6 örnek sorudan eğitim öncesi __4_ tanesi doğru, eğitim sonrası __4_ tanesi doğru.

- **Neden böyle olmuş olabilir?**
  - Finansta doğruluk arttı, çünkü olumsuz ya da olumluyu anlamak bir beceri ve eğitim setinde bu beceriyi kattı böylelikle doğruluk sayımız arttı  ___
  - Tıpta doğruluk artmadı,cunki finastaki gibi bir beceriden çok bir bilgi vardı  ___

---

## ⚠️ Kod düzeltmesi (24 Kasım 2026) – D2 ve D3 yeniden yapıldı

- **Sorun:** Federe deneylerde her istemci her turda verisini **yeniden karıştırıp** ilk 200 soruyu kullanıyordu. Bu yüzden bazı sorular 2-3 kez görüldü, her istemcinin verisinin **~%33'ü hiç görülmedi**. Baseline (D1) ise 2000 sorunun hepsini birer kez görmüştü, yani karşılaştırma tam adil değildi.
- **Düzeltme:** Veri bir kez karıştırılıyor, her tur sıradaki 200 soruyu alıyor (tur 1 → 1-200, tur 2 → 201-400 ...). Artık 5 turda 1000 sorunun hepsi tam bir kez görülüyor.
- **Sonuç:** D2 ve D3 düzeltilmiş kodla tekrar çalıştırıldı. Aşağıdaki tablolarda **yeni (v2)** sonuçlar var. Eski sonuçlar `results/federe_noniid_v1.csv` ve `results/federe_iid_v1.csv` dosyalarında duruyor. Eski ile yeni arasındaki farklar 5 puanın altında, yani düzeltme ana sonucu değiştirmedi.

---

## D2 – Federe öğrenme, non-IID (A = sadece tıp, B = sadece finans)

- **Tarih:** 4 Kasım 2026 (ilk), 24 Kasım 2026 (düzeltilmiş kodla tekrar)
- **Ne yaptım:** Flower simülasyonu, 2 istemci, 5 tur, her turda her istemci 50 adım (toplam 500 adım, baseline ile aynı). Sunucu FedAvg ile ortalama aldı. Veri istemcilerden hiç çıkmadı.
- **Sonuç (tur tur, v2):**

| Tur | Tıp | Finans | Ağda giden toplam |
|---|---|---|---|
| 0 | %37,0 | %58,0 | 0 MB |
| 1 | %36,5 | %61,0 | 8,7 MB |
| 2 | %37,0 | %68,0 | 17,3 MB |
| 3 | %40,0 | %72,0 | 26,0 MB |
| 4 | %40,0 | %75,0 | 34,6 MB |
| 5 | %40,0 | %71,0 | 43,3 MB |

- **Eski çalıştırma (v1) son tur:** Tıp %37,0, finans %74,5
- **Baseline ile karşılaştırma:** Finans: federe %71,0, baseline %75,5 (4,5 puan, sınırda). Tıp: federe %40,0, baseline %37,5 (2,5 puan, şans).
- **Süre:** 10,6 dakika. Yavaş çalıştı, çünkü bilgisayar yeniden başlayınca "istemciler ekran kartını sırayla kullansın" ayarı sıfırlanmıştı. Ayar düzeltildi; artık `federe.py` her çalıştırmada bunu kendisi yapıyor.
- **Tam model gönderilseydi:** ~1 GB × 4 transfer × 5 tur ≈ 20 GB. LoRA ile: 43 MB.

### Bu kısmı SEN dolduracaksın

- Hastane (A) hiç finans sorusu görmedi. Ortak model yine de finansta %71'e çıktı, çünkü ___
- Federe öğrenme, verileri tek yerde toplamaya (baseline) göre ___ (daha iyi / neredeyse aynı / çok daha kötü) sonuç verdi.
- Ağ trafiği açısından LoRA kullanmanın faydası: ___

---

## D3 – Federe öğrenme, IID (iki istemcide de karışık tıp + finans)

- **Tarih:** 5 Kasım 2026 (ilk), 24 Kasım 2026 (düzeltilmiş kodla tekrar)
- **Ne yaptım:** D2 ile aynı ayarlar. Tek fark: aynı 2000 soru karıştırılıp ikiye bölündü, her istemcide ~500 tıp + ~500 finans var.
- **Sonuç (tur tur, v2):**

| Tur | Tıp | Finans | Ağda giden toplam |
|---|---|---|---|
| 0 | %37,0 | %58,0 | 0 MB |
| 1 | %37,0 | %66,0 | 8,7 MB |
| 2 | %36,0 | %71,5 | 17,3 MB |
| 3 | %36,5 | %65,0 | 26,0 MB |
| 4 | %40,5 | %71,5 | 34,6 MB |
| 5 | %37,5 | %73,0 | 43,3 MB |

- **Eski çalıştırma (v1) son tur:** Tıp %36,5, finans %74,0
- **Gözlem:** Finans 3. turda 71,5 → 65'e düştü (6,5 puan), sonra 71,5 ve 73'e geri çıktı. Bu bir **dalgalanma**, kalıcı bir bozulma değil. Federe öğrenmede her turda iki istemcinin ortalaması alındığı için bir turluk sarsıntılar olabiliyor.
- **Süre:** 7,6 dakika
- **Not:** İlk denemede (5 Kasım) ekran kartı belleği dolduğu için deney çok yavaşladı (19 dakikada 1 tur bile bitmedi). Deneyi durdurup ekran kartını kullanan programları (Teams, Chrome, Spotify) kapattım ve yeniden başlattım.

### Üç deneyin karşılaştırması (son tur, v2)

| | Tıp | Finans | Veri paylaşıldı mı? |
|---|---|---|---|
| "Hep en sık şıkkı seç" (akılsız tahmin) | %35,5 | %40,5 | – |
| Eğitimsiz model | %37,0 | %58,0 | – |
| D1 Baseline (merkezi) | %37,5 | %75,5 | Evet |
| D2 Federe non-IID | %40,0 | %71,0 | Hayır |
| D3 Federe IID | %37,5 | %73,0 | Hayır |

- **Finans sıralaması:** D1 (75,5) > D3 IID (73) > D2 non-IID (71). Bu sıra teorinin beklentisiyle uyumlu: non-IID'de finans güncellemesi, finansı hiç görmemiş hastanenin güncellemesiyle ortalanıp "sulanıyor". Ama farklar 5 puanın altında; tek çalıştırmayla bu sıralamanın kesin olduğunu söyleyemeyiz. Kesin cevap için farklı seed'lerle tekrar gerekiyor.
- **Tıp:** Bütün deneylerde %37-40 arasında. "Hep A de" stratejisi bile %35,5 alıyor, yani tıp öğrenilmedi.

### Sonuçların arkasında ne var? (24 Kasım'da yapılan kontrol)

Modelin hangi şıkları seçtiğini saydık (200 finans sorusu):

| | A (olumsuz) | B (nötr) | C (olumlu) |
|---|---|---|---|
| Gerçek cevaplar | 56 | 63 | 81 |
| Eğitimsiz model seçti | 93 | **1** | 106 |
| Eğitilmiş model (D1) seçti | 64 | **56** | 80 |

- Eğitimsiz model "nötr" cevabını neredeyse **hiç** vermiyordu. Finanstaki artışın büyük kısmı, modelin bu veri setinde "nötr" cevabını kullanmayı öğrenmesinden geliyor. Yani model finans **bilgisi** değil, finans haberlerini **bu veri setinin kurallarına göre sınıflandırma becerisi** öğrendi.
- Tıpta model eğitimden sonra A şıkkını daha sık seçmeye başladı (50 → 77 kez). Eğitim verisinde en sık doğru cevap A olduğu için model "A sık doğru çıkıyor" kalıbını öğrendi, tıp bilgisi değil.

### Bu kısmı SEN dolduracaksın

- IID ile non-IID arasında finansta ___ puan fark var. 200 soruda bu ___ soru eder.
- Bu yüzden şunu söyleyebilirim: verilerin istemciler arasında farklı dağılması (non-IID) bizim deneyimizde ___

---

## D4 – Sadece yerel eğitim (işbirliği YOK)

- **Tarih:** 30 Kasım 2026
- **Ne yaptım:** Hastane (A) ve finans şirketi (B) ayrı ayrı, sadece kendi verileriyle eğitildi (`yerel.py`). Her şey federe istemciyle aynıydı: aynı başlangıç, aynı sorular aynı sırayla, 5 tur × 50 adım. Tek fark: turlar arasında kimseyle ortalama alınmadı. Ağ trafiği 0 MB.
- **Tahminim:** Hastane finansta federe gibi ~%71'e çıkar. (Yanlış çıktı!)
- **Sonuç (tur tur):**

| Tur | Yerel A (hastane) Tıp | Yerel A Finans | Yerel B (finans) Tıp | Yerel B Finans |
|---|---|---|---|---|
| 0 | %37,0 | %58,0 | %37,0 | %58,0 |
| 1 | %29,5 | %61,0 | %39,0 | %71,0 |
| 2 | %35,5 | %42,5 | %39,5 | %71,5 |
| 3 | %42,5 | %40,5 | %41,5 | %65,0 |
| 4 | %39,0 | **%30,0** | %37,0 | %72,5 |
| 5 | %39,5 | **%42,5** | %39,5 | %72,5 |

- **Karşılaştırma (son tur):**

| Model | Tıp | Finans | Ağ trafiği |
|---|---|---|---|
| Yerel A (hastane tek başına) | %39,5 | **%42,5** | 0 MB |
| Yerel B (finans şirketi tek başına) | %39,5 | %72,5 | 0 MB |
| **D2 Federe non-IID (ortak model)** | **%40,0** | **%71,0** | 43 MB |
| D1 Baseline (veri tek yerde) | %37,5 | %75,5 | – |

- **Ana bulgu:** Hastane tek başına eğitince finans doğruluğu **düştü**: eğitimsiz modelin %58'inden %42,5'e (bir turda %30'a kadar). Sadece tıp sorularıyla eğitilen model, daha önce bildiği finans becerisini kısmen **unuttu**. Bu durumun adı **"yıkıcı unutma" (catastrophic forgetting)**. Federe öğrenmeye katılınca hastanenin modeli finansta **%71** aldı, yani işbirliği hastaneye **+28,5 puan** kazandırdı.
- **Finans şirketi için:** Tek başına %72,5, federe modelde %71. Fark 1,5 puan, yani şans. İşbirliği finans şirketine zarar vermedi.
- **Tıp:** Bütün modellerde %39,5-40. İşbirliği tıpta ne kazandırdı ne kaybettirdi (tıp zaten öğrenilemiyor).
- **Süre:** A ~3,2 dk, B ~3,0 dk (Flower olmadığı için federe deneyden hızlı)

### ⭐ Ana bulgu (rapor özeti, sunumun son slaytı ve mülakat için)

> ⚠️ **21 Aralık 2026:** Bu sürüm eski (dengesiz) veriye ait. Güncel ana bulgu aşağıdaki **"Veri düzeltmesi (v3)"** bölümünde.

> Yalnızca kendi tıp verisiyle eğitilen hastane modeli, finans görevinde yıkıcı unutma yaşayarak %58'den %42,5'e geriledi. Federe öğrenmede ise finans şirketinin güncellemeleri her turda ortalamaya katıldığından bu unutma önlendi ve hastanenin de kullandığı ortak model finansta %71'e ulaştı. Böylece işbirliği hastaneye, hiçbir veri paylaşmadan 28,5 puanlık bir kazanç sağladı; finans şirketi ise bu işbirliğinden kayda değer bir kayıp yaşamadı (%72,5'e karşı %71).

- **Neden güvenilir?** 28,5 puanlık fark, 200 soruluk sınavdaki şans dalgalanmasının (±3-5 puan) çok üstünde. Projedeki en büyük ve en net fark bu.
- **Sınırlama:** Tek çalıştırma. Farklı seed'lerle tekrarlanıp doğrulanması planlanıyor.
- **"Bir kez mi çıktı?" sorusuna cevap:** "Evet, tek çalıştırma. Ama 28,5 puanlık fark şans dalgalanmasının çok üstünde, bu yüzden sonucun gerçek olduğuna güveniyorum. Zaman kalırsa farklı seed'lerle tekrarlayıp doğrulayacağım."

### Bu kısmı SEN dolduracaksın

- Tahminim ___ idi, gerçek sonuç ___ çıktı.
- Hastane federe öğrenmeye katılarak finansta ___ puan kazandı.
- Bu deney federe öğrenme hakkında şunu gösteriyor: ___

---

## ⚠️ Veri düzeltmesi (21 Aralık 2026) – Tıp şıkları dengelendi, D1–D4 yeniden yapıldı (v3)

- **Sorun (kısayol öğrenme / shortcut learning):** Tıp sorularında doğru cevap en çok A'ydı (eğitimde A:308 B:275 C:238 D:179, testte A %35,5). Model "emin değilsem A de" kısayolunu öğrenebiliyordu ve testte de bu kısayol ödüllendiriliyordu. Tıp sonucu (%36,5) ile "hep A" stratejisi (%35,5) neredeyse aynıydı, yani modelin gerçekten ne bildiği ölçülemiyordu.
- **Düzeltme:** `prepare_data.py` içinde `TIP_SIKLARI_DENGELE = True`. Her tıp sorusunda doğru şık önceden belirlenen bir yere taşındı, yanlış şıklar karıştırıldı. Doğru cevap A/B/C/D'ye **tam eşit** dağıldı (eğitimde 250'şer, testte 50'şer). Artık "hep A" stratejisi en fazla **%25** alır.
- **Değişmeyenler (kontrol edildi):** Aynı sorular, aynı sırada; şık metinleri ve doğru cevaplar aynı; **finans verisi birebir aynı**; 512 token sınırını aşan soru yok. Ayrı rastgele sayı üreteci (seed 43) kullanıldığı için soru seçimi değişmedi.
- **Eski veri ve sonuçlar:** `~/fedlora_proje/data_eski`, `~/fedlora_proje/results_eski` (hiçbir şey silinmedi).

### Yeni sonuçlar (son tur, v3) – eskileriyle karşılaştırma

| Deney | Tıp eski | **Tıp yeni** | Finans eski | **Finans yeni** |
|---|---|---|---|---|
| Eğitimsiz model | %37,0 | **%36,0** | %58,0 | **%58,0** |
| D1 Baseline (veri tek yerde) | %37,5 | **%36,5** | %75,5 | **%75,5** |
| D2 Federe non-IID | %40,0 | **%31,0** | %71,0 | **%74,5** |
| D3 Federe IID | %37,5 | **%32,5** | %73,0 | **%75,5** |
| D4 Hastane tek başına | %39,5 | **%31,0** | %42,5 | **%40,0** |
| D4 Finans şirketi tek başına | %39,5 | **%34,5** | %72,5 | **%71,5** |

Tur tur (yeni): D2 finans 58 → 61,5 → 70,5 → 71,5 → 74,5 → 74,5. Hastane tek başına finans 58 → 57,5 → 56 → 56 → 57 → **40** (unutma son turda ani geldi).

### Ne öğrendik?

1. **Ana bulgu korundu, hatta güçlendi:** Hastane tek başına finansta %40, federe modelde %74,5 → **+34,5 puan**. Finans şirketi için fark 3 puan (şans), yani zarar yok.
2. **Federe ≈ merkezi:** Federe non-IID (%74,5) ile verinin tek yerde toplandığı baseline (%75,5) arasında sadece 1 puan fark var. Veri hiç paylaşılmadan neredeyse aynı sonuç.
3. **Model tıbbı zaten biliyor:** Dengeli testte şans %25, eğitimsiz Qwen %36 alıyor. Bu ~11 puan gerçek bilgi (ön eğitimden gelen). Eski veride bunu "hep A" (%35,5) ile karıştırıyorduk.
4. **Kısa eğitim tıp bilgisi eklemiyor:** Eğitimden sonra tıp %31–38 arasında gidip geliyor (gürültü). İnce ayar modele **görev öğretir** (finans: haberi sınıflandırmak, %58 → %75), **bilgi öğretmez** (tıp).
5. **Dikkat:** Son turda tıpın birkaç deneyde %31'e düşmesi gürültü sınırında. Tek çalıştırma; kesin konuşmak için farklı seed'lerle tekrar gerekir.

### ⭐ Güncel ana bulgu (v3)

> ⚠️ Bu paragraf tek çalıştırmaya (seed 42) dayanıyor. **3 tekrarlı ve daha güvenilir sürümü aşağıdaki "Tekrar deneyi" bölümünde.**

> Yalnızca kendi tıp verisiyle eğitilen hastane modeli, finans görevinde yıkıcı unutma yaşayarak %58'den %40'a geriledi. Federe öğrenmeye katıldığında ise ortak model finansta %74,5'e ulaştı; bu, tüm verinin tek yerde toplandığı merkezi eğitimin (%75,5) neredeyse aynısı. Böylece işbirliği hastaneye, hiçbir veri paylaşmadan 34,5 puanlık bir kazanç sağladı; finans şirketi ise kayda değer bir kayıp yaşamadı (%71,5'e karşı %74,5).

### Bu kısmı SEN dolduracaksın

- Şıkları dengelemeden önce tıp sonucunu ___ sanıyordum, dengeledikten sonra ___ olduğunu gördüm.
- "İnce ayar görev öğretir, bilgi öğretmez" cümlesini kendi kelimelerimle şöyle anlatırım: ___

---

## Tekrar deneyi (21 Aralık 2026) – "Tek çalıştırma mı, şans mı?"

- **Ne yaptım:** D2 (federe non-IID) ve D4'ün hastane kısmını (tek başına) 3 farklı seed ile çalıştırdım: 42, 43, 44. Veri ve test aynı; sadece rastgelelik değişti (başlangıç LoRA'sı, soruların tur sırası, dropout).
- **Komut:** `python federe.py --seed 43 --etiket seed43`, `FEDLORA_SEED=43 python yerel.py A`
- **Sonuç dosyaları:** `federe_noniid_seed43/44.csv`, `yerel_A_seed43/44.csv` (seed 42 = `federe_noniid.csv`, `yerel_A.csv`)

### Finans doğruluğu, son tur (%)

| | Seed 42 | Seed 43 | Seed 44 | **Ortalama** |
|---|---|---|---|---|
| Federe (hastanenin de kullandığı ortak model) | 74,5 | 72,5 | 74,0 | **73,7** |
| Hastane tek başına | 40,0 | 57,0 | 34,0 | **43,7** |
| **Fark** | +34,5 | +15,5 | +40,0 | **+30,0** |

Tur tur finans:
- Federe: 58 → 61,5/62/62 → 70,5/70/71,5 → 71,5/71,5/72 → 74,5/74/75,5 → 74,5/72,5/74 (üç seed neredeyse aynı)
- Hastane tek başına: seed 42 son turda çöktü (57 → 40), seed 43 hiç çökmedi (~57), seed 44 ilk turdan çöktü (36 → 34)

### Ne öğrendik?

1. **Federe öğrenme istikrarlı:** 3 tekrarda da %72,5–74,5.
2. **Tek başına eğitim öngörülemez:** 3 denemenin 2'sinde hastane finansı ciddi şekilde unuttu (%40, %34), 1'inde unutmadı ama gelişemedi de (%57 ≈ eğitimsiz %58). Hiçbir denemede %60'ı geçemedi.
3. **Fark şans değil:** Ortalama +30 puan, en kötü durumda bile +15,5 puan (gürültü sınırı ~5 puan).
4. **Tıp (gözlem):** Federe modelde üç seed'de de tıp 4. turda ~%39, 5. turda ~%32 (eğitimsiz %36'nın altı). Şimdilik sadece not.
5. **Aynı seed = birebir aynı sonuç değil:** GPU hesapları çok küçük farklar üretebiliyor. Aynı seed'le tekrar çalıştırınca 1. turda 1,5–2 puan (3–4 soru) fark çıktı. Bu yüzden lab ile simülasyonu ±5 puan içinde karşılaştırıyoruz.

### ⭐ Güncel ana bulgu (3 tekrarlı, sunum ve mülakat için)

> Federe öğrenme, hastaneyi hiç finans verisi görmeden finansta 3 tekrarın hepsinde ~%74'e taşıdı; bu, tüm verinin tek yerde toplandığı merkezi eğitimin (%75,5) neredeyse aynısı. Tek başına eğitimde ise sonuç öngörülemez: 3 denemenin 2'sinde model daha önce bildiği finans becerisini unuttu (yıkıcı unutma), hiçbirinde gelişemedi. Federe öğrenmenin hastaneye kazancı ortalama +30 puan, en kötü durumda bile +15,5 puan. Yani federe öğrenme sadece daha iyi değil, aynı zamanda daha istikrarlı.

- **"Tek çalıştırma mı?" sorusuna cevap:** "Hayır, 3 tekrar yaptım. İlk çalıştırmadaki +34,5'in bir kısmının şanstan geldiğini gördüm ve ortalama ile en kötü durumu raporladım."

---

## İleride yapılacak deneyler – unutma listesi

Öncelik sırasıyla:

- [x] **D4 – Sadece yerel eğitim:** Hastane federasyona katılmayıp tek başına eğitseydi ne olurdu? Federe öğrenmenin faydasını gösterir.
- [x] **Tıp şıklarını dengeleme (21 Aralık):** Kısayol öğrenme kapatıldı, D1–D4 yeniden yapıldı (v3).
- [ ] **LoRA rank (r = 4, 8, 16):** r=4 ile LoRA ve ağ trafiği yarıya iner. Soru: doğruluk düşer mi?
- [ ] **16 bit gönderim:** LoRA sayıları 32 bit yerine 16 bitle gönderilirse trafik yarıya iner (43 → ~22 MB). Doğruluk bozulur mu?
- [x] **Tekrar (seed 42, 43, 44) – D2 ve hastane tek başına:** Yapıldı (21 Aralık), ana bulgu doğrulandı.
- [ ] **Tekrar – D1 ve D3:** D1 > IID > non-IID sıralaması gerçek mi, şans mı? (öncelik düşük)
- [ ] *(Zaman kalırsa)* **Tur × adım dengesi:** 1×250, 5×50, 10×25 (toplam eğitim aynı). Daha az tur = daha az trafik.

---

## Lab'da (3 Mac) yapılacaklar – unutma listesi

- [ ] Gerçek ağ trafiğini ölç ve buradaki hesapla (5 turda 43 MB) karşılaştır. Bilgisayarda simülasyon yaptığımız için MB'lar sadece hesaplandı, gerçekten ağdan geçmedi.
