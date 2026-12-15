# CSE303 Project – ML classifiers: Time / Memory / Energy / Performance

## Kurulum
    pip install -r requirements.txt

## Çalıştırma
    python benchmark.py --dataset synthetic --repeats 1 --fractions 0.1,1.0   # hızlı deneme (indirme yok)
    python benchmark.py                                                         # asıl deney: Adult (OpenML id 1590), 5 tekrar
    python analyze.py                                                           # tablo + grafikler -> results/

Varsayılanlar: modeller lr,knn,dt,rf,svm; veri oranları %10,25,50,75,100; 5 tekrar; 1 thread.
Başka OpenML veri seti: `--dataset openml:<id>` | Model seçimi: `--models lr,rf,svm`
Script yarıda kesilirse aynı komutla tekrar çalıştırın, biten koşumları atlar.

## Ölçümler
- Süre: perf_counter (fit ve predict ayrı)
- RAM: psutil ile RSS örnekleme; raporda "delta" (artış) kullanın, mutlak değer baz belleği de içerir
- Enerji: CodeCarbon (kuruluysa) + CPU kullanımına dayalı tahmin E = P_avg * T. `--tdp` ve `--idle-power` değerlerini kendi CPU'nuza göre girin.
- Başarı: Accuracy, Precision, Recall, F1 (`--auc` ile ROC-AUC)

## Çıktılar (results/)
raw_results.csv, summary.csv, table_full_size.csv/.tex, empirical_exponents.csv, fig_*.png/pdf, system_info.json (donanım/sürüm bilgisi, rapora koyun)

## Notlar
- GPU kullanılmıyor, raporda açıkça belirtin.
- Aynı bilgisayarda, diğer programlar kapalıyken, şarja takılı çalıştırın. Üç kişi farklı makinede koşturup sonuçları karıştırmayın.