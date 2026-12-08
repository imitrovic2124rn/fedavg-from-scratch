# Projekat 1 — FedAvg from Scratch

Početni projekat za federativno učenje u Pythonu i PyTorchu, bez Flowera.
Mali MLP prepoznaje cifre iz MNIST-a. Poredimo centralizovani SGD i FedAvg
sa istom arhitekturom, istim početnim težinama i istim train/test skupovima.


## Primer izvršenog eksperimenta

| Pristup | Test accuracy posle 15 rundi | Test loss |
| --- | --- | --- |
| Centralizovani SGD | 93,82% | 0,1971 |
| FedAvg | 92,77% | 0,2556 |

![MNIST: centralizovani SGD i FedAvg](examples/mnist_iid/learning_curves.png)

[CSV rezultati](examples/mnist_iid/results.csv) i
[konfiguracija eksperimenta](examples/mnist_iid/config.json) nalaze se u
`examples/mnist_iid/`. Ovo su rezultati izvršenog treninga sa seed-om 42.
Svih 25 testova prolazi; detalji provera su u [VERIFIKACIJA.md](VERIFIKACIJA.md).
Objašnjenje koda i jedne runde je u [VODIC.md](VODIC.md).

Primer grafikona možeš obnoviti bez treninga:

```bash
python main.py --plot-only --output-dir examples/mnist_iid
```

## Pokretanje na Windowsu

Preuzmi projekat ili kloniraj repozitorijum, otvori terminal u njegovom direktorijumu i pokreni:

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe main.py
```

Aktivacija virtuelnog okruženja nije potrebna kada koristiš punu putanju
do njegovog Pythona. Koristi 64-bitni Python; projekat je proveren sa Pythonom 3.12.
MNIST se pri prvom pokretanju preuzima u `data/`. Dalji treninzi koriste tu kopiju.
Testovi koriste male veštačke skupove i rade bez preuzimanja MNIST-a.

## Pokretanje na Linuxu / macOS-u

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python main.py
```

Na Linuxu možeš pre instaliranja ostalih zavisnosti izabrati CPU pakete:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
```

## Podrazumevani eksperiment

| Stavka | Vrednost |
| --- | --- |
| Dataset | MNIST, cifre 0–9, slike 28 × 28 |
| Train | 10.000 nasumično izabranih primera iz zvaničnog train skupa |
| Test | Ceo zvanični test skup: 10.000 primera |
| Klijenti | 5, po 2.000 primera, sve particije disjunktne |
| Podela | Nasumična IID podela, fiksirana tokom treninga |
| Model | Flatten → Linear(784, 64) → ReLU → Linear(64, 10) |
| Optimizator | SGD bez momentuma, learning rate 0,05 |
| Batch size | 64 |
| Globalne runde | 15; svi klijenti učestvuju u svakoj rundi |
| Lokalne epohe | 1 po klijentu i rundi |
| Centralni baseline | 15 epoha nad istih 10.000 train primera |
| Seed / uređaj | 42 / CPU, 2 PyTorch niti |

Svaki pristup obrađuje ukupno 150.000 train primera, računajući ponavljanja
kroz epohe. To je jednak budžet po broju obrađenih primera, a ne jednak broj
uzastopnih SGD koraka jednog modela, isto trajanje ili isti komunikacioni trošak.
Jedna oznaka na x-osi predstavlja globalnu rundu za FedAvg i grupu od
`local_epochs` centralizovanih epoha za baseline.

Slučajna IID podela ne garantuje potpuno iste procente svih cifara kod svakog
klijenta. Svaki klijent dobija uzorak iz istog izmešanog train skupa; oznake se
ne koriste za namensko razdvajanje klasa. U `partitions.json` možeš videti
raspodelu klasa i indekse primera po klijentima.

## Fajlovi

| Fajl | Odgovornost |
| --- | --- |
| `model.py` | Arhitektura malog MLP-a, bez BatchNorm-a |
| `data.py` | Učitavanje MNIST-a, izbor podskupa i disjunktne IID particije |
| `client.py` | `train_epoch` i `local_train`, privatna kopija modela i lokalni SGD |
| `server.py` | `aggregate`, `evaluate` i `run_federated` |
| `main.py` | Argumenti, isti početni modeli, centralni baseline, CSV, grafikon i težine |
| `tests/test_aggregation.py` | Ručni ponderisani prosek, jedan klijent, nejednake veličine, izolacija i neispravni ulazi |
| `tests/test_client.py` | Lokalni trening ne menja globalni model ni sledećeg klijenta |
| `tests/test_data.py` | Bez preklapanja i gubitka primera, ponovljiva i nejednaka podela |
| `tests/test_server.py` | Evaluacija sa kraćim poslednjim batch-em, jedan klijent = SGD, isti početak klijenata u rundi |
| `VODIC.md` | Objašnjenja pojmova, jedne runde i pitanja za samoproveru |
| `VERIFIKACIJA.md` | Rezultati i provere izvršene nad isporučenim projektom |

## Šta se dešava u jednoj rundi

1. Server ima globalne težine `w_t`.
2. Svaki klijent kroz `deepcopy(global_model)` dobija nezavisan model sa tim težinama.
3. Klijent radi lokalni SGD samo nad svojom particijom.
4. Vraća kopiju svog `state_dict` i broj lokalnih primera `n_k`.
5. Server tek posle svih klijenata računa `w_(t+1) = Σ_k (n_k / N) · w_k`, gde je `N = Σ_k n_k`.
6. Server postavlja nove težine i meri loss i accuracy na odvojenom test skupu.

Klijenti se ovde izvršavaju redom u jednom Python procesu. To je simulacija
federativnog algoritma: lokalni trening dobija samo lokalnu particiju,
a agregacija samo težine i brojeve primera. Nema mrežnog transporta.

## Rezultati i grafikon

Posle `python main.py` dobijaš:

| Putanja | Sadržaj |
| --- | --- |
| `outputs/results.csv` | Test loss i accuracy oba pristupa za rundu 0 i sve trening runde |
| `outputs/learning_curves.png` | Dva panela: test accuracy i test loss |
| `outputs/config.json` | Parametri, veličine particija i verzije ključnih biblioteka |
| `outputs/partitions.json` | Indeksi unutar izabranog train podskupa i broj primera po klasi |
| `outputs/models.pt` | Konačni `state_dict` centralizovanog i federativnog modela |

CSV kolone su `method,round,test_loss,test_accuracy,train_examples_seen`.
Accuracy u CSV-u je broj između 0 i 1; na grafikonu je prikazan u procentima.
`train_examples_seen` je kumulativni broj obrađenih train primera, sa ponavljanjima.
Runda 0 prikazuje iste početne, netrenirane modele i ima nula obrađenih primera.

Grafikon možeš ponovo nacrtati samo iz CSV-a:

```bash
python main.py --plot-only
```

To ne preuzima MNIST i ne pokreće trening. Putanje `data/` i `outputs/` su
podrazumevano relativne direktorijumu projekta, bez obzira odakle pokreneš skriptu.
Novo pokretanje u istom izlaznom direktorijumu zamenjuje prethodne rezultate.

## Korisni eksperimenti

Brza provera pre punog treninga:

```bash
python main.py --rounds 2 --train-size 1000 --test-size 500 --output-dir outputs/smoke
```

Tri klijenta sa različitim brojem primera, uz istu nasumičnu IID podelu:

```bash
python main.py --clients 3 --client-sizes 1000 3000 6000 --output-dir outputs/unequal
```

Njihovi doprinosi agregaciji su 10%, 30% i 60%. Broj vrednosti mora odgovarati
broju klijenata, a zbir vrednosti veličini train skupa.

Dve lokalne epohe i 20 globalnih rundi:

```bash
python main.py --rounds 20 --local-epochs 2 --output-dir outputs/epochs2
```

Baseline tada radi 40 centralizovanih epoha, kako bi oba pristupa obradila
isti ukupan broj primera. Promena `local_epochs` zato menja i budžet rada.

Ceo MNIST train skup:

```bash
python main.py --train-size 60000 --output-dir outputs/full
```

Obnavljanje grafikona drugog eksperimenta:

```bash
python main.py --plot-only --output-dir outputs/unequal
```

## Ponovljivost i tumačenje

Seed kontroliše početni model, izbor train podskupa, particije i shuffle
batch-eva. CPU trening koristi determinističke PyTorch operacije. Jednake
verzije biblioteka i isto okruženje daju ponovljiv eksperiment; ne očekuj
bit-po-bit iste rezultate na svakom hardveru i svakoj verziji biblioteka.

Ne postoji uslov da FedAvg pobedi centralni baseline. Gledaj da li globalni
model uči, da li test loss opada i da li razumeš razliku između lokalnih
koraka i centralnog treninga. Test skup se koristi samo za merenje:
ne ulazi u optimizator, agregaciju, izbor najboljeg checkpointa ili early stopping.
U ovom početnom projektu hiperparametri su unapred zadati. Za njihovo podešavanje
u daljem radu uvedi zaseban validation skup.

## Provera da je projekat savladan

- [ ] Mogu da pokrenem testove i trening.
- [ ] Znam šta model prima, a šta vraća.
- [ ] Razlikujem batch, epohu i globalnu rundu.
- [ ] Mogu ručno da izračunam ponderisani prosek dva klijenta.
- [ ] Znam zašto `state_dict()` sam nije nezavisna kopija.
- [ ] Mogu da objasnim zašto svih pet klijenata u rundi kreće od istih težina.
- [ ] Znam gde su trening podaci, a gde se koristi test skup.
- [ ] Mogu da obnovim grafikon iz CSV-a bez treninga.
- [ ] Mogu bez gledanja u kod da ispričam jednu federativnu rundu.

## Primarni izvori

- [Originalni FedAvg rad — McMahan i saradnici, 2017](https://proceedings.mlr.press/v54/mcmahan17a.html)
- [PyTorch: state_dict, kopiranje i čuvanje modela](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
- [Torchvision: MNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)
