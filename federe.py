# =====================================================================
#  ADIM 3: FEDERE EĞİTİMİ BAŞLAT (Flower simülasyonu, bu bilgisayarda)
#  Çalıştırma:  python federe.py            (non-IID: A sadece tıp, B sadece finans)
#               python federe.py --iid      (IID: iki istemciye karışık veri)
#               python federe.py --tur 1    (sadece 1 tur, hızlı deneme)
#               python federe.py --etiket prova   (sonuçlar federe_noniid_prova.csv'ye yazılır)
#               python federe.py --etiket prova --devam   (kesintiden sonra kalınan turdan devam)
#               python federe.py --seed 43 --etiket seed43  (tekrar deneyi: farklı rastgelelik)
#
#  Bu dosya sadece "flwr run" komutunu doğru ayarlarla çalıştırır ve
#  ekrandaki gereksiz mesajları (Ray'in Windows uyarıları) gizler.
#  Asıl kod: server_app.py (sunucu) ve client_app.py (istemci)
# =====================================================================
import os
import subprocess
import sys
from pathlib import Path

import config

# Çıktı bir dosyaya yönlendirilse bile Türkçe karakterler yüzünden çökmesin
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

bolme ="iid" if "--iid" in sys.argv else "noniid"
tur = sys.argv[sys.argv.index("--tur") + 1] if "--tur" in sys.argv else str(config.TUR_SAYISI)
etiket = sys.argv[sys.argv.index("--etiket") + 1] if "--etiket" in sys.argv else ""
devam = "true" if "--devam" in sys.argv else "false"
seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0  # 0 = varsayılan (42)

# Ayarlar (ortam değişkenleri)
ortam = os.environ.copy()
ortam["FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION"] = "1"  # Flower kütüphaneleri baştan indirmesin
ortam["FLWR_DISABLE_UPDATE_CHECK"] = "1"                      # "yeni sürüm var" uyarısı çıkmasın
ortam["PYTHONIOENCODING"] = "utf-8"                           # Türkçe karakterler bozulmasın
ortam["PYTHONUTF8"] = "1"
ortam["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
ortam["TRANSFORMERS_VERBOSITY"] = "error"

# flwr ve flower-superlink programları, şu an çalışan Python'un yanında duruyor.
# Bu klasörü PATH'in (Windows'un program arama listesi) başına ekliyoruz; yoksa flwr,
# arka planda flower-superlink'i başlatmak istediğinde onu bulamıyor.
program_klasoru = Path(sys.executable).parent
ortam["PATH"] = str(program_klasoru) + os.pathsep + ortam.get("PATH", "")
flwr = program_klasoru / ("flwr.exe" if os.name == "nt" else "flwr")

# Her istemciye 1 ekran kartı ayır → istemciler ekran kartını SIRAYLA kullanır.
# Bu ayar yapılmazsa iki istemci + sunucu aynı anda karta yüklenir, 6 GB bellek dolar
# ve eğitim 5-10 kat yavaşlar. Flower bu ayarı bazen sıfırladığı için her seferinde yeniden yapıyoruz.
# (Ekran kartı yoksa, örneğin Mac'te, 0 veriyoruz; yoksa istemciler hiç başlayamaz.)
import torch
gpu = "1.0" if torch.cuda.is_available() else "0.0"
ayar = subprocess.run([str(flwr), "federation", "simulation-config", "@none/default", "local",
                       "--client-resources-num-gpus", gpu, "--client-resources-num-cpus", "2"],
                      env=ortam, capture_output=True, text=True, encoding="utf-8", errors="replace")
if ayar.returncode != 0:
    print("UYARI: istemci ekran kartı ayarı yapılamadı, deney yavaş çalışabilir:\n", ayar.stdout, ayar.stderr)

komut =[str(flwr), "run", ".", "--stream", "--run-config", f"bolme='{bolme}' tur-sayisi={tur} etiket='{etiket}' devam={devam} seed={seed}"]
print("Çalıştırılıyor:", " ".join(komut), "\n")

# Çıktıyı satır satır oku; sadece işe yarayanları göster
gizle = ("(raylet)", "warnings.warn", "FutureWarning", "HF_TOKEN", "unauthenticated", "it/s]")
islem = subprocess.Popen(komut, env=ortam, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", cwd=os.path.dirname(__file__) or ".")
for satir in islem.stdout:
    satir = satir.rstrip()
    if not satir or any(g in satir for g in gizle) or satir.endswith(")\x1b[0m"):
        continue
    if "ClientAppActor" in satir and satir.split("]")[-1].strip() in ("", "\x1b[0m"):
        continue  # istemcilerden gelen boş satırlar
    print(satir, flush=True)
sys.exit(islem.wait())
