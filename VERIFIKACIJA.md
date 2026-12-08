# Izvršene provere

Provere su izvršene nad isporučenim kodom 8. decembra 2026. Ovo su stvarni
rezultati pokretanja, a ne očekivane ili ručno upisane vrednosti u CSV-u.

## Podrazumevani eksperiment

Komanda: `python main.py`.

- MNIST: 10.000 train primera i svih 10.000 test primera.
- 5 nasumičnih disjunktnih IID particija sa po 2.000 primera.
- MLP 784 → 64 → 10, ReLU, bez BatchNorm-a.
- 15 globalnih rundi, 1 lokalna epoha, batch size 64, SGD sa `lr=0.05`.
- Seed 42, CPU, 2 PyTorch niti.
- Iste početne težine za oba pristupa.
- Svaki pristup ukupno obrađuje 150.000 train primera, sa ponavljanjima.

| Model | Test accuracy, runda 0 | Test accuracy, runda 15 | Test loss, runda 15 |
| --- | --- | --- | --- |
| Centralizovani SGD | 11,35% | 93,82% | 0,197144 |
| FedAvg | 11,35% | 92,77% | 0,255588 |

Prikazane su konačne vrednosti posle unapred zadatih 15 rundi, bez biranja
najbolje runde na test skupu. Loss i accuracy mogu da osciluju tokom treninga.

## Automatski testovi

`python -m pytest -q`: **25 passed**.

Testovi pokrivaju ručni ponderisani prosek, nejednake brojeve primera,
jednog klijenta, nezavisnu memoriju rezultata i nepromenjene ulaze agregacije,
odbijanje neispravnih stanja, izolaciju lokalnog treninga, disjunktne
particije, ponovljivost podele i računanje evaluacije sa kraćim poslednjim
batch-em. Provereno je i da svi klijenti u istoj rundi počinju od istih težina.

## Ponovljeni eksperiment

Podrazumevani trening je izvršen drugi put u zasebnom izlaznom direktorijumu.
Poređenjem celih fajlova potvrđeni su identični:

- `results.csv`: sve 32 vrste metrika, uključujući rundu 0 oba pristupa.
- `partitions.json`: isti indeksi i brojevi primera po klasama.
- `learning_curves.png`: isti grafikon.

Za `results.csv` SHA-256 je:

```text
5a12906f6f17fb2f27dc76497ddae3b26b137955f5ab3b3dd56f3e9915dc9063
```

## Dodatne provere

Izvršen je i mali eksperiment sa 3 klijenta, particijama od 100, 300 i 600
primera, 2 runde i 500 odvojenih test primera. Trening i izlazni fajlovi su
uspešno završeni. Ovaj kratki eksperiment proverava izvršavanje nejednakih
particija; njegove metrike ne služe za poređenje sa punim eksperimentom.

Komanda `python main.py --plot-only` uspešno je obnovila grafikon iz CSV-a,
čak i uz prosleđenu nepostojeću putanju za dataset. Ta grana ne učitava MNIST.

Provereno je da CSV sadrži runde 0–15 za oba pristupa, da su accuracy
vrednosti u intervalu [0, 1], i da svih 10.000 izabranih train indeksa pripada
tačno jednoj klijentskoj particiji.

## Okruženje

| Komponenta | Verzija |
| --- | --- |
| Python | 3.12.16 |
| PyTorch | 2.15.0+cpu |
| Torchvision | 0.29.2+cpu |
| NumPy | 2.3.5 |
| Matplotlib | 3.10.8 |
| Pytest | 9.2.0 |

`requirements-tested.txt` navodi iste verzije glavnih zavisnosti bez
platformskog `+cpu` sufiksa. Za CPU build PyTorcha koristi komandu sa CPU
indeksom iz README-a. Podrazumevani `requirements.txt` dozvoljava i druge
kompatibilne verzije; tada su moguće male numeričke razlike.
