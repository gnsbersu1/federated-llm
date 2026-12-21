# =====================================================================
#  SUNUCU (ServerApp)
#
#  Sunucunun elinde HİÇ veri yok. Yaptığı iş:
#    1. Boş (henüz bir şey öğrenmemiş) LoRA ağırlıklarını hazırla
#    2. Her turda: istemcilere dağıt → eğitsinler → geri topla → ortalamasını al (FedAvg)
#    3. Her turun sonunda ortak modeli sınava sok (tıp ve finans doğruluğu)
#    4. Tur başına ağda kaç MB gidip geldiğini hesapla
#    5. Her turdan sonra sonucu (CSV) ve ortak LoRA'yı diske kaydet
#       → elektrik kesilirse "devam=true" ile kalınan turdan sürdürülür
#
#  Sınav (test) soruları sadece ÖLÇMEK için. Eğitimde hiç kullanılmıyor.
# =====================================================================
import csv
import glob
import os
import re
import time

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
from peft import get_peft_model_state_dict, set_peft_model_state_dict

import config
import ortak

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    bolme = context.run_config["bolme"]
    tur_sayisi = context.run_config["tur-sayisi"]
    etiket = context.run_config.get("etiket", "")   # ör. "lab" → federe_noniid_lab.csv
    devam = context.run_config.get("devam", False)  # true → son kaydedilen turdan devam et
    ad = f"federe_{bolme}" + (f"_{etiket}" if etiket else "")
    os.makedirs(config.SONUC_KLASORU, exist_ok=True)
    csv_yolu = os.path.join(config.SONUC_KLASORU, f"{ad}.csv")
    lora_klasoru = os.path.join(config.SONUC_KLASORU, f"{ad}_lora")  # her turun LoRA'sı burada

    ortak.log_dosyasina_da_yaz(f"{ad}_sunucu")
    device = ortak.cihaz_sec()
    test = ortak.jsonl_oku("test")
    seed = ortak.seed_kur(context.run_config)
    print(f"\n=== FEDERE EĞİTİM: bölme={bolme}, {tur_sayisi} tur, 2 istemci, etiket='{etiket}', seed={seed} ===")

    # --- 1) Başlangıç LoRA'sı (boş: modele henüz hiçbir etkisi yok) ---
    ortak.seed_ayarla()
    model, _ = ortak.model_yukle(device)
    baslangic = {k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()}
    del model
    lora_mb = sum(v.numel() * v.element_size() for v in baslangic.values()) / 1e6

    # --- Elektrik kesildiyse: kaldığımız turu bul ---
    kaydirma = 0           # kaç tur daha önce bitmişti
    onceki_dakika = 0.0    # önceki çalışmada geçen süre (toplam süreye eklenir)
    kayitli = sorted((int(re.search(r"tur_(\d+)\.pt$", y).group(1)), y)
                     for y in glob.glob(os.path.join(lora_klasoru, "tur_*.pt")))
    if devam and kayitli and os.path.exists(csv_yolu):
        kaydirma, son_yol = kayitli[-1]
        baslangic = torch.load(son_yol, weights_only=True)
        with open(csv_yolu, encoding="utf-8") as f:
            onceki_dakika = float(list(csv.DictReader(f))[-1]["gecen_dakika"])
        print(f"[Sunucu] DEVAM: {kaydirma}. turdaki kayıt bulundu, {kaydirma + 1}. turdan devam ediliyor.")
        if kaydirma >= tur_sayisi:
            print("[Sunucu] Bu deneyin bütün turları zaten bitmiş. Yapılacak bir şey yok.")
            return
    else:
        if devam:
            print("[Sunucu] DEVAM istendi ama kayıtlı tur yok → baştan başlıyor.")
        # Eski sonuçların üzerine yazmamak için onları kenara al (silmiyoruz)
        zaman = time.strftime("%Y%m%d_%H%M%S")
        for eski in (csv_yolu, lora_klasoru):
            if os.path.exists(eski):
                yeni_ad = eski.replace(ad, f"{ad}_eski_{zaman}")
                os.rename(eski, yeni_ad)
                print(f"[Sunucu] Önceki sonuç kenara alındı: {yeni_ad}")
    os.makedirs(lora_klasoru, exist_ok=True)

    baslama = time.time()

    def sinav(flower_turu: int, arrays: ArrayRecord) -> MetricRecord | None:
        """Her tur sonunda Flower bunu çağırır: ortak modeli 400 soruluk sınava sokar.
        tur=0 → hiç eğitim yapılmadan önceki durum."""
        tur = kaydirma + flower_turu  # devam ediyorsak Flower 1'den sayar, biz gerçek turu yazarız
        if flower_turu == 0 and kaydirma > 0:
            return None  # bu turun sonucu kesintiden önce zaten kaydedilmişti

        model, tok = ortak.model_yukle(device)
        set_peft_model_state_dict(model, arrays.to_torch_state_dict())
        sonuc = ortak.alan_bazli_degerlendir(model, test, tok, device)
        del model
        torch.cuda.empty_cache() if device == "cuda" else None

        # Ağ trafiği: her turda her istemciye LoRA gider (indirme) ve geri gelir (yükleme)
        ag_mb = tur * 2 * 2 * lora_mb  # tur × 2 istemci × 2 yön × LoRA boyutu
        ortak.sonuc_yazdir(f"\n[Sunucu] tur {tur}", sonuc)
        print(f"[Sunucu] şu ana kadar ağda giden toplam (hesaplanan): {ag_mb:.1f} MB")

        satir = {
            "tur": tur,
            "dogruluk_tip": round(sonuc["dogruluk"]["tip"], 1),
            "dogruluk_finans": round(sonuc["dogruluk"]["finans"], 1),
            "dogruluk_ortalama": round(sonuc["dogruluk"]["ortalama"], 1),
            "loss_tip": round(sonuc["loss"]["tip"], 4),
            "loss_finans": round(sonuc["loss"]["finans"], 4),
            "toplam_ag_mb": round(ag_mb, 2),
            "gecen_dakika": round(onceki_dakika + (time.time() - baslama) / 60, 2),
            "saat": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        # Önce sonucu, SONRA LoRA'yı kaydet: devam ederken hep sonucu yazılmış son turdan başlanır
        ortak.csv_satir_ekle(csv_yolu, satir)
        if tur > 0:
            torch.save(arrays.to_torch_state_dict(), os.path.join(lora_klasoru, f"tur_{tur}.pt"))
        print(f"[Sunucu] tur {tur} kaydedildi → {csv_yolu}")
        return MetricRecord({k: float(v) for k, v in satir.items() if k != "saat"})

    # --- 2) FedAvg stratejisi ---
    # fraction_train=1.0     → her turda istemcilerin HEPSİ eğitime katılsın
    # fraction_evaluate=0.0  → istemcilerde ayrıca ölçüm yapma; sınavı sunucu yapıyor
    strateji = FedAvg(fraction_train=1.0, fraction_evaluate=0.0)
    strateji.start(
        grid=grid,
        initial_arrays=ArrayRecord(baslangic),
        num_rounds=tur_sayisi - kaydirma,  # devam ediyorsak sadece kalan turlar
        train_config=ConfigRecord({"tur-kaydirma": kaydirma}),  # istemciler gerçek turu bilsin
        evaluate_fn=sinav,
    )
    # (Sonuçlar her turdan sonra zaten kaydedildi; burada ayrıca yazmaya gerek yok.)
    print(f"\nDeney bitti. Sonuçlar: {csv_yolu}  (LoRA boyutu {lora_mb:.2f} MB)")
