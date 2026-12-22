# Lab Rehberi — 3 Mac mini ile Federe LoRA

| Bilgisayar | Görevi | IP (A1'de öğrenilir, buraya not et) | Kullandığı veri |
|---|---|---|---|
| **Mac1** | Sunucu (SuperLink + sınav) | `192.168.5.___` | `test.jsonl` |
| **Mac2** | İstemci A — hastane | `192.168.5.___` | `istemciA_noniid.jsonl` |
| **Mac3** | İstemci B — finans şirketi | `192.168.5.___` | `istemciB_noniid.jsonl` |

⚠️ Lab'ın ağı zaten kurulu (192.168.5.x). **IP ayarlarını DEĞİŞTİRME**, kablolara dokunma; Mac'lerin mevcut IP'lerini kullanıyoruz.
Aşağıdaki komutlarda `<Mac1-IP>` gördüğün yere Mac1'in IP'sini yaz.

Veri repo'daki `data.zip` içinde (5 dosya, ~1,7 MB). Hepsi her Mac'e konur, her Mac yalnızca kendi dosyasını okur.

---

# BÖLÜM A — Kurulum günü (bir kez yapılır, İNTERNET GEREKİR)

### A1. Mac'i tanı (her Mac'te, hiçbir şeyi değiştirmez)
Terminal'i aç: `Cmd + Boşluk` → **Terminal** → Enter. Sonra:
```
echo "IP: $(ipconfig getifaddr en0)"; echo "Cip: $(uname -m)"; echo "macOS: $(sw_vers -productVersion)"; curl -sI https://github.com | head -1
```
| Satır | Anlamı |
|---|---|
| `IP: 192.168.5.x` | Mac'in ağdaki adresi → yukarıdaki tabloya not et |
| `IP:` boş | Ethernet `en0` değil ya da kablo bağlı değil → `networksetup -listallhardwareports` ile Ethernet'in `Device:` adına bak |
| `Cip: arm64` | Apple çipi (M1/M2...) ✅ |
| `HTTP/2 200` | İnternet var ✅ (kurulum için gerekli) |

**Ekranın fotoğrafını çek.**

Mac'lerin birbirini gördüğünü test et (Mac2'den ve Mac3'ten):
```
ping -c 3 <Mac1-IP>
```
`3 packets received` görmelisin.

### A2. Python ortamı (her Mac'te)
İnternet gerekli (A1'de `HTTP/2 200` gördüysen tamam).
```
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
uv venv ~/fedlora --python 3.11
source ~/fedlora/bin/activate
uv pip install torch==2.14.1 transformers==5.20.1 peft==0.21.2 datasets==4.8.5 accelerate==1.15.0 "flwr[simulation]==1.40.0"
```
- `uv`: Python'u ve paketleri hızlı kuran araç.
- `~/fedlora`: projeye özel Python ortamı. Laptoptakiyle aynı sürümler kullanılır.

### A3. Kod ve veri (her Mac'te)
Kod GitHub'dan zip olarak iner (`git` gerekmez; repo herkese açık, giriş gerekmez). Veri (`data.zip`) kodun içinde gelir:
```
mkdir -p ~/fedlora_proje && cd ~/fedlora_proje
curl -L -o kod.zip https://github.com/gnsbersu1/federated-llm/archive/refs/heads/main.zip
unzip -q kod.zip && mv federated-llm-main federated-llm && rm kod.zip
unzip -q federated-llm/data.zip
ls data
```
Kod sonradan güncellenirse: `cd ~/fedlora_proje && rm -rf federated-llm` yapıp ilk üç satırı tekrarla (veri ve sonuçlar silinmez).
5 dosya görmelisin: `istemciA_iid`, `istemciA_noniid`, `istemciB_iid`, `istemciB_noniid`, `test` (hepsi `.jsonl`).

### A4. Ortam testi + Qwen'i indirme (her Mac'te)
```
cd ~/fedlora_proje/federated-llm
python scripts/test_env.py
```
- İlk çalıştırmada Qwen'i indirir (~1 GB). Sonra bilgisayarda kalır, bir daha indirmez.
- Sonunda LoRA boyutunu (~2.16 MB) ve hata olmadığını görmelisin.
- **Ekranın fotoğrafını çek** (sürümler kanıt olarak lazım).

### A5. Flower bağlantı ayarı (SADECE Mac1)
```
mkdir -p ~/.flwr
cat >> ~/.flwr/config.toml <<'EOF'

[superlink.lab]
address = "127.0.0.1:8000"
insecure = true
EOF
cat ~/.flwr/config.toml
```
Bu ayar `flwr run . lab` komutuna "deneyi bu bilgisayardaki santrale gönder" der.

### A6. Prova (kurulum günü bitmeden)
Aşağıdaki B bölümünü **`tur-sayisi=1 etiket='lab_prova'`** ile bir kez çalıştır. Sonuç geliyorsa kurulum tamamdır.
İlk çalıştırmada Mac1'de "gelen bağlantılara izin verilsin mi?" sorusu çıkarsa → **İzin Ver**.

---

# BÖLÜM B — Deney günü (her deneyde)

## Deneyler ve etiketler
| Deney | Komuttaki ayar | Amaç |
|---|---|---|
| Light | `tur-sayisi=1 etiket='lab_light'` | Sistem gerçek ağda çalışıyor mu, 1 tur ne kadar sürüyor? |
| Asıl (D2) | `tur-sayisi=5 etiket='lab_d2'` | Simülasyondaki sonuç (finans ~%74,5) lab'da da çıkıyor mu? |
| Tekrar | `tur-sayisi=5 etiket='lab_seed43' seed=43` | Gerçek ağda da tekrarlanıyor mu? (simülasyonda seed 43: finans %72,5) |

`seed` yazılmazsa 42 kullanılır. Seed sadece Mac1'deki komuta yazılır, Flower onu bütün Mac'lere kendisi dağıtır.

## Hangi dosya nerede oluşur? (`~/fedlora_proje/results/`)
| Mac | Dosya | İçinde |
|---|---|---|
| Mac1 | `federe_noniid_<etiket>.csv` | ⭐ Her turun sonucu: doğruluk, MB, süre, saat |
| Mac1 | `federe_noniid_<etiket>_lora/tur_N.pt` | Her turun LoRA'sı (devam için) |
| Mac1 | `log_federe_noniid_<etiket>_sunucu.txt` | Sunucunun saatli kaydı |
| Mac2 | `log_federe_noniid_<etiket>_istemciA.txt` | Hastanenin saatli kaydı |
| Mac3 | `log_federe_noniid_<etiket>_istemciB.txt` | Finans şirketinin saatli kaydı |

## Adım 0 — Hazırlık
- [ ] Kablolar takılı, `ping` çalışıyor.
- [ ] Wi-Fi **kapalı** (bütün trafik kablodan geçsin).
- [ ] Elektrik kesintisi saat kaçta? Deney **en az 1 saat önce** bitmeli.
- [ ] Günlüğe başlama saati yazıldı.

## Adım 1 — Her Terminal penceresinde önce
```
source ~/fedlora/bin/activate
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
export HF_HUB_OFFLINE=1
```
- 1: projenin Python ortamını aç.
- 2: Flower paketleri baştan indirmeye kalkmasın.
- 3: Qwen'i internette arama, bilgisayardaki kopyayı kullan (Wi-Fi kapalıyken takılmasın).

## Adım 2 — Sırayla başlat (sıra önemli)
**① Mac1 — santral**
```
caffeinate -i flower-superlink --insecure --host 0.0.0.0 --port 8000
```
**② Mac2 — hastane**
```
caffeinate -i flower-supernode --insecure --superlink <Mac1-IP>:8000 --node-config "partition-id=0"
```
**③ Mac3 — finans**
```
caffeinate -i flower-supernode --insecure --superlink <Mac1-IP>:8000 --node-config "partition-id=1"
```
✅ Mac1'de iki kez `Activated node` görmelisin.
(`caffeinate -i` = program çalışırken Mac uyumasın.)

## Adım 3 — Trafik: BAŞLANGIÇ (Mac2, yeni Terminal)
```
netstat -ib -I en0 | head -2
```
`Ibytes` (gelen) ve `Obytes` (giden) → **fotoğraf çek.**

## Adım 4 — Deneyi başlat (Mac1, yeni Terminal)
```
cd ~/fedlora_proje/federated-llm
flwr run . lab --stream --run-config "bolme='noniid' tur-sayisi=5 etiket='lab_d2'"
```

## Adım 5 — İzle (lab'dan ayrılma!)
| Nereye bak | Sağlıklı ✅ | Sorun ⚠️ |
|---|---|---|
| Mac2, Mac3 | `tur 1: 1-200. sorular`, `adım 25`, `adım 50` | `Error`, `Traceback` ya da 10 dk boyunca yeni satır yok |
| Mac1 | `[Sunucu] tur N doğruluk: ...` ve `kaydedildi` | Kırmızı hata |
| 3 Mac'in log'u | Hepsinde aynı `seed=...` (Mac1 başlıkta, Mac2/Mac3 `eğitiliyor... (seed=...)`) | Seed'ler farklı |

Beklenen (laptop simülasyonu, dengeli veri, 21 Aralık; ±5 puan normal):
| Tur | Tıp | Finans |
|---|---|---|
| 0 (eğitimsiz) | ~%36 | ~%58 |
| 1 | ~%33 | ~%61,5 |
| 5 | ~%31 | ~%74,5 |

Tıp her turda %31–38 arasında gidip gelir, bu normal (kısa eğitim tıp bilgisi eklemiyor). Asıl bakılacak sayı **finans**.
Mac'te hesaplama laptoptan farklı (float32), birkaç puanlık fark beklenir.

## Adım 6 — Trafik: BİTİŞ (Mac2)
```
netstat -ib -I en0 | head -2
```
**Fotoğraf çek.** Bitiş − başlangıç = gerçek trafik. Beklenen: 5 turda Mac2 için ~21 MB (gelen + giden).

## Adım 7 — Kaydet ve yedekle (her Mac)
```
cd ~/fedlora_proje && zip -r sonuclar_$(hostname -s)_$(date +%Y%m%d_%H%M).zip results
```
- Zip'i **kendine e-postala** (Wi-Fi'ı bunun için açabilirsin; deney bitti).
- Lab, kablolar ve ekranlar → **fotoğraf** (sunum için).
- Günlüğe yaz: tarih ve saatler, etiket, son tur sonucu, ölçülen trafik, sorun var mıydı.

## Adım 8 — Kapat
Her Terminal'de **Ctrl + C**: önce Mac2 ve Mac3, en son Mac1.

---

# ⚡ Elektrik kesilirse
1. Elektrik gelince **Adım 1 ve 2**'yi tekrarla (santral → hastane → finans).
2. Aynı komutu sonuna `devam=true` ekleyerek çalıştır:
   ```
   flwr run . lab --stream --run-config "bolme='noniid' tur-sayisi=5 etiket='lab_d2' devam=true"
   ```
3. Ekranda `DEVAM: N. turdaki kayıt bulundu ...` satırını görmelisin.
   Kaydedilmiş turlar tekrar yapılmaz, sonuçlar aynı CSV'ye eklenir.

⚠️ Mac yeniden açılınca trafik sayacı sıfırlanır. Kesintili deneyin trafiği ölçülmüş sayılmaz; trafiği ayrı, temiz bir çalıştırmada ölçeriz.

---

# 🆘 Sık sorunlar
| Belirti | Muhtemel sebep | Çözüm |
|---|---|---|
| `ping` cevap vermiyor | Kablo takılı değil ya da IP yanlış yazıldı | Kabloları ve A1'deki IP'yi kontrol et, olmazsa Salih'e sor (IP ayarını kendin değiştirme) |
| İstemci `Activated` olmuyor | Mac1'de santral çalışmıyor ya da güvenlik duvarı | Mac1'de Adım 2'yi kontrol et, "İzin Ver" de |
| `No such file ... .jsonl` | Veri yanlış klasörde | `ls ~/fedlora_proje/data` → 5 dosya olmalı |
| Qwen indirmeye çalışıp takılıyor | `HF_HUB_OFFLINE=1` yazılmadı ya da model hiç indirilmedi | Adım 1; olmazsa Wi-Fi açıp `test_env.py` |
| `flwr run` "lab bulunamadı" diyor | A5 yapılmadı | Mac1'de A5 |
