# =====================================================================
#  Şık dağılımı kontrolü: Model hangi şıkları seçiyor?
#  Çalıştırma (proje klasöründen):  python scripts/sik_dagilimi.py
#
#  Soru: Model gerçekten öğreniyor mu, yoksa bir kısayol mu buldu?
#  (ör. "hep A de" ya da "nötr'ü hiç söyleme")
#  Bunu anlamak için 400 test sorusunda modelin seçtiği harfleri sayıp
#  gerçek cevapların harfleriyle karşılaştırıyoruz.
#
#  İki model ölçülür: eğitimsiz model ve D1 baseline (results/baseline_adapter).
#  Sonuçlar deney_gunlugu.md → "Sonuçların arkasında ne var?" bölümünde.
#  Süre: ekran kartında birkaç dakika.
# =====================================================================
import collections
import os
import sys

# scripts/ klasöründen çalıştırınca proje dosyalarını (config, ortak) bulabilmek için
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import config
import ortak

device = ortak.cihaz_sec()
test = ortak.jsonl_oku("test")
tok = AutoTokenizer.from_pretrained(config.MODEL_ADI)
dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
temel = AutoModelForCausalLM.from_pretrained(config.MODEL_ADI, dtype=dtype).to(device)


def dagilim(model, ad):
    """Her alan için: model hangi harfi kaç kez seçti, gerçekte doğru harf kaç kez?"""
    for alan in config.ALANLAR:
        sorular = [o for o in test if o["category"] == alan]
        tahmin = [ortak.sik_tahmin_et(model, tok, o, device) for o in sorular]
        gercek = collections.Counter(o["dogru"] for o in sorular)
        dogru_sayisi = sum(t == o["dogru"] for t, o in zip(tahmin, sorular))
        print(f"{ad:10s} {alan:7s} "
              f"seçtiği={dict(sorted(collections.Counter(tahmin).items()))} "
              f"gerçek={dict(sorted(gercek.items()))} "
              f"doğruluk=%{100 * dogru_sayisi / len(sorular):.1f}")


# 1) Eğitimsiz model
dagilim(temel, "eğitimsiz")

# 2) D1 baseline'da eğitilmiş LoRA'yı takıp tekrar ölç
model = PeftModel.from_pretrained(temel, os.path.join(config.SONUC_KLASORU, "baseline_adapter"))
dagilim(model, "baseline")

# 3) Eğitim verisinde doğru cevap hangi harfe yığılmış? (tıp: A en sık → "A de" kısayolu)
egitim = ortak.jsonl_oku("istemciA_noniid")
print("Tıp eğitim verisinde doğru harfler:",
      dict(sorted(collections.Counter(o["dogru"] for o in egitim).items())))
