# Gemma 4 2B Düzce Staj Asistanı

Bu proje, Düzce Üniversitesi Bilgisayar Mühendisliği Bölümü staj sürecine ilişkin sorulara cevap verebilen bir dil modeli geliştirmeyi amaçlamaktadır. Amaç, temel bir model ile LoRA ile ince ayar uygulanmış modeli karşılaştırmalı olarak değerlendirmek ve staj konusundaki sorulara daha doğru cevaplar üretmesini sağlamaktır.

## Hugging Face Bağlantıları
- Veri seti: [umutagrmn/duzce-bm-staj-sikca-sorulan-sorular](https://huggingface.co/datasets/umutagrmn/duzce-bm-staj-sikca-sorulan-sorular)
- LoRA modeli: [umutagrmn/gemma_4_2b_lora](https://huggingface.co/umutagrmn/gemma_4_2b_lora)
- Model card: [MODEL_CARD.md](MODEL_CARD.md)


## Kullanım Örneği
Bu model, uygun bir temel model ile LoRA adaptörü birleştirilerek kullanılabilir. Aşağıdaki örnek, kullanım mantığını göstermektedir:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base_model_id = "<base-model-id>"
adapter_model_id = "umutagrmn/gemma_4_2b_lora"

tokenizer = AutoTokenizer.from_pretrained(base_model_id)
base_model = AutoModelForCausalLM.from_pretrained(base_model_id)
model = PeftModel.from_pretrained(base_model, adapter_model_id)

prompt = "Düzce Üniversitesinde staj başvurusu nasıl yapılır?"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=200)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Atıf
Bu modeli kullanırsanız, lütfen ilgili depo ve Hugging Face kaynaklarını referans gösterin.


## Dataset Hazırlama Süreci
- Düzce Üniversitesi Bilgisayar Mühendisliği Bölümü staj sayfasında sıkça sorulan sorular ve bu sorulara bağlı olarak oluşturulan sentetik soru-cevap örnekleri kullanıldı.
- Toplam 360 soru-cevap çiftinden oluşan train verisi hazırlandı.
- Buna ek olarak 140 soru-cevap çiftinden oluşan test veri seti oluşturuldu.
- Hazırlanan tüm veriler, Gemma, Qwen gibi modellerde kullanılabilecek JSONL formatına dönüştürüldü.

## Model Fine-Tuning Süreci
- Unsloth üzerinde bulunan Gemma 4 E2B-Text hazır notebook kullanılarak fine-tuning işlemi gerçekleştirildi.
- Eğitim süreci 15 GB VRAM kapasitesine sahip T4 GPU üzerinde yürütüldü.
- Kullanılan temel ayarlar şunlardı: max_seq_length = 512, load_in_4bit = True, r = 16, lora_alpha = 16, lora_dropout = 0.05, bias = "none", use_gradient_checkpointing = "unsloth", num_train_epochs = 2.
- Fine-tuning sırasında yaklaşık 25,337,856 parametre eğitilebilir hale getirildi; toplam model parametre sayısı ise 5,148,515,872 idi. Bu, yaklaşık %0.49 oranında eğitilebilir parametre kullanıldığı anlamına gelir.
- Eğitim süreci boyunca loss değerleri genel olarak düşüş gösterdi; toplam eğitim yaklaşık 3.84 dakika sürdü. Peak reserved memory değeri yaklaşık 12.014 GB olarak ölçüldü.
- Amaç, stajla ilgili sorulara daha bağlamsal ve doğru cevaplar üretme kapasitesini artırmaktı.

## Model Test Süreci
- Test süreci, [evaluate_models.py](evaluate_models.py) ve [evaluate_models_colab.ipynb](evaluate_models_colab.ipynb) dosyaları üzerinden yürütüldü.
- Önce [test.jsonl](test.jsonl) dosyası yüklenir ve her örnek için soru, referans cevap ve kategori bilgileri ayrıştırılır.
- Base model ve LoRA uyarlamalı model, aynı test soruları üzerinde cevap üretir.
- Üretilen cevaplar, referans cevaplarla karşılaştırılır; exact match ve OpenAI tabanlı judge değerlendirmesi ile iki modelin performansı karşılaştırılır.
- OpenAI tabanlı judge değerlendirmesi, her örnek için iki cevabı karşılaştırır ve şu yapıda bir JSON döndürür:

```json
{
      "sample_id": 116,
      "category": "firma",
      "question": "Staj yaptığım firmada yalnızca Endüstri Mühendisi çalışıyor. Bu firmada staj yapabilir miyim?",
      "reference_answer": "Endüstri mühendisinin yazılım, donanım, siber güvenlik veya yapay zeka gibi Bilgisayar Mühendisliği alanında çalışıyor olması durumunda staj yapabilirsiniz.",
      "base_answer": "Bu durum biraz karmaşık ve birkaç farklı açıdan değerlendirilmesi gereken bir durumdur. İşte bu durumu analiz etmeniz ve karar vermeniz için size yardımcı olacak bazı düşünceler ve atabileceğiniz adımlar:\n\n### 1. Stajın Amacı ve Beklentileriniz\n\nÖncelikle, stajdan ne beklediğinizi netleştirmeniz gerekiyor:\n\n* **Öğrenme Hedefiniz Nedir?** Bilgisayar mühendisliği alanında hangi becerileri kazanmak istiyorsunuz? (Yazılım geliştirme, algoritmalar, veri yapıları, sistem analizi vb.)",
      "lora_answer": "Hayır. Staj yaptığınız firmada staj yapabilmek için staj komisyonunda en az bir Endüstri Mühendisi bulunması gerekmektedir.",
      "judge_winner": "lora",
      "judge_reason": "B cevabı, referans cevaba daha sadık ve doğru bir bilgi sunmaktadır. A cevabı ise belirsiz ve gereksiz detaylar içermektedir.",
      "base_score": 40,
      "lora_score": 90,
      "exact_match_base": false,
      "exact_match_lora": false
    },
```

- Bu çıktı daha sonra script tarafında işlenerek hangi modelin daha başarılı olduğu belirlenir. Sonuçlar [eval_results/results.json](eval_results/results.json), [eval_results/summary.md](eval_results/summary.md), [eval_results/results_2.json](eval_results/results_2.json) ve [eval_results/results_2.md](eval_results/results_2.md) dosyalarına kaydedilir.

## Değerlendirme Sonuçları
140 örnek üzerinden yapılan değerlendirmede aşağıdaki sonuçlar elde edilmiştir:
- Base win %: 13.57
- LoRA win %: 85.0
- Tie %: 1.43
- Base judge score avg %: 52.39
- LoRA judge score avg %: 81.14

Bu sonuçlar, ince ayar edilmiş LoRA modelinin temel modele göre daha iyi performans gösterdiğini desteklemektedir.



### Kategori Bazında Karşılaştırma

| Kategori | N | Base Win % | LoRA Win % | Tie % | Base Score % | LoRA Score % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| basvuru | 70 | 15.71 | 84.29 | 0.0 | 52.21 | 79.71 |
| belge_yukleme | 7 | 14.29 | 85.71 | 0.0 | 55.71 | 89.29 |
| diger | 17 | 17.65 | 76.47 | 5.88 | 53.82 | 82.35 |
| firma | 3 | 0.0 | 66.67 | 33.33 | 58.33 | 86.67 |
| obs | 17 | 11.76 | 88.24 | 0.0 | 43.53 | 80.0 |
| rapor_defter | 15 | 13.33 | 86.67 | 0.0 | 62.0 | 81.0 |
| tarih_sure | 11 | 0.0 | 100.0 | 0.0 | 48.18 | 88.18 |


### Bu Ölçeklerin Anlamları
- Win %: Bir soruda hangi modelin cevabı daha iyi bulunduğunu gösterir. Örneğin, LoRA win % 85.0 ise 140 sorunun yaklaşık 119'unda LoRA modelinin cevabı daha üstün bulunmuştur.
- Tie %: İki modelin cevaplarının benzer kaliteye sahip olduğu durumların oranıdır. Örneğin, Tie % 1.43 ise sadece çok az sayıda örnekte iki cevap eşit değerlendirilmiştir.
- Exact match %: Modelin cevabının referans cevaba tam olarak eşleşip eşleşmediğini gösterir. Örneğin referans cevap "Hayır" ise modelin de tam olarak "Hayır" yazması durumunda bu ölçekte başarılı sayılır. Bu değerlendirmede her iki model için %0.0 olduğu için tam eşleşme görülmemiştir.
- Judge score avg %: Değerlendirme jürisinin verdiği ortalama kalite puanını ifade eder. Örneğin bir cevaba 80 puan verildiğinde, bu modelin ortalaması yükselir. Burada LoRA'nın 81.14 ortalama puanı, temel modele göre daha yüksek kalitede cevap verdiğini göstermektedir.

## Proje Dosyaları
- [train.jsonl](train.jsonl): eğitim verisi
- [test.jsonl](test.jsonl): değerlendirme verisi
- [evaluate_models.py](evaluate_models.py): yerel değerlendirme ve karşılaştırma akışı
- [evaluate_models_colab.ipynb](evaluate_models_colab.ipynb): Google Colab ortamında çalışan değerlendirme akışı
