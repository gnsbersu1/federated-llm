# =====================================================================
#  D4: SADECE YEREL EĞİTİM (federe YOK, işbirliği YOK)
#  Çalıştırma:  python yerel.py        (önce hastane A, sonra finans şirketi B)
#               python yerel.py A      (sadece hastane)
#               python yerel.py B      (sadece finans şirketi)
#
#  Soru: Hastane federasyona katılmayıp SADECE kendi verisiyle eğitseydi ne olurdu?
#
#  Adil karşılaştırma için federe istemcinin yaptığının AYNISINI yapar, tek fark:
#  her turdan sonra başkasıyla ortalama ALINMAZ.
#    - aynı başlangıç LoRA'sı (aynı seed)
#    - aynı sorular, aynı sırayla (ortak.tur_dilimi)
#    - 5 tur × 50 adım = 250 adım, her tur sonunda aynı 400 soruluk sınav
#
#  Kaydedilenler: results/yerel_A.csv, results/yerel_B.csv
#  (sütunlar federe_*.csv ile aynı; ağ trafiği hep 0, çünkü kimseye bir şey gönderilmiyor)
# =====================================================================
import csv
import os
import sys
import time

import config
import ortak

istemciler = [a for a in sys.argv[1:] if a in ("A", "B")] or ["A", "B"]
device = ortak.cihaz_sec()
test = ortak.jsonl_oku("test")
os.makedirs(config.SONUC_KLASORU, exist_ok=True)
print(f"Cihaz: {device}")

for istemci in istemciler:
    alan = config.NONIID_ISTEMCI_ALANI[istemci]
    veri = ortak.jsonl_oku(f"istemci{istemci}_noniid")
    print(f"\n=== YEREL EĞİTİM: İstemci {istemci} ({alan}), {len(veri)} soru, {config.TUR_SAYISI} tur ===")

    # Sunucudaki gibi aynı seed → federe deneylerle aynı başlangıç LoRA'sı
    ortak.seed_ayarla()
    model, tok = ortak.model_yukle(device)

    kayitlar = []
    baslama = time.time()

    def sinav(tur):
        sonuc = ortak.alan_bazli_degerlendir(model, test, tok, device)
        ortak.sonuc_yazdir(f"[Yerel {istemci}] tur {tur}", sonuc)
        kayitlar.append({
            "tur": tur,
            "dogruluk_tip": round(sonuc["dogruluk"]["tip"], 1),
            "dogruluk_finans": round(sonuc["dogruluk"]["finans"], 1),
            "dogruluk_ortalama": round(sonuc["dogruluk"]["ortalama"], 1),
            "loss_tip": round(sonuc["loss"]["tip"], 4),
            "loss_finans": round(sonuc["loss"]["finans"], 4),
            "toplam_ag_mb": 0.0,  # yerel eğitimde ağdan hiçbir şey gitmiyor
            "gecen_dakika": round((time.time() - baslama) / 60, 2),
        })

    sinav(0)  # eğitimden önce
    for tur in range(1, config.TUR_SAYISI + 1):
        ortak.seed_ayarla(config.SEED + tur)  # federe istemciyle aynı rastgelelik
        dilim, bas = ortak.tur_dilimi(veri, tur)
        print(f"[Yerel {istemci}] tur {tur}: {bas + 1}-{bas + len(dilim)}. sorular, "
              f"{config.LOKAL_ADIM} adım eğitiliyor...")
        yukleyici = ortak.veri_yukleyici(dilim, tok, config.BATCH_BOYUTU, karistir=False)
        ortak.egit(model, yukleyici, device, max_adim=config.LOKAL_ADIM)
        sinav(tur)

    ek = "" if config.SEED == 42 else f"_seed{config.SEED}"  # tekrar deneyleri eskisinin üzerine yazmasın
    yol = os.path.join(config.SONUC_KLASORU, f"yerel_{istemci}{ek}.csv")
    with open(yol, "w", newline="", encoding="utf-8") as f:
        yazici = csv.DictWriter(f, fieldnames=list(kayitlar[0].keys()))
        yazici.writeheader()
        yazici.writerows(kayitlar)
    print(f"Sonuçlar kaydedildi: {yol}")

    del model
    if device == "cuda":
        import torch
        torch.cuda.empty_cache()
