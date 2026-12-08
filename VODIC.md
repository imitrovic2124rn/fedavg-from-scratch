# Kako da razumeš ovaj projekat

## Šta zapravo pravimo

Pravimo model koji sliku rukom napisane cifre svrstava u jednu od deset klasa,
od 0 do 9. Zatim isti zadatak rešavamo na dva načina.

Kod centralizovanog treninga jedan model direktno uči nad svih 10.000 train
primera. Kod FedAvg-a pet klijenata ima po 2.000 primera. Svaki lokalno
izmeni svoju kopiju modela, a server njihove težine spoji u novi globalni model.

U oba slučaja znamo tačnu cifru za svaku train sliku, pa je ovo nadgledano
učenje. Federativno učenje ovde određuje kako su podaci i trening organizovani.

## Minimum PyTorch-a koji treba da znaš

| Pojam u kodu | Šta znači u ovom projektu |
| --- | --- |
| `Tensor` | Višedimenzionalni niz: slike, oznake, težine ili gradijenti |
| `nn.Module` | Model koji čuva slojeve i njihove parametre |
| `forward` | Računanje izlaznih ocena za ulazne slike |
| `nn.Linear` | Sloj koji računa `x W^T + b` |
| `ReLU` | Menja negativne vrednosti u nulu; daje modelu nelinearnost |
| `CrossEntropyLoss` | Mera greške klasifikacije koja prima logits i tačne klase |
| `loss.backward()` | Izračunava gradijente parametara |
| `optimizer.step()` | Menja parametre na osnovu gradijenata |
| `optimizer.zero_grad()` | Čisti gradijente pre sledećeg batch-a |
| `state_dict()` | Mapa naziva parametara i trajnih buffera na njihove tenzore |
| `load_state_dict(...)` | Postavlja parametre modela na prosleđene vrednosti |
| `deepcopy(model)` | Pravi model sa nezavisnim parametrima |
| `detach().cpu().clone()` | Odvoji tensor od autograd grafa i napravi nezavisnu CPU kopiju |

Model vraća deset **logits** vrednosti za svaku sliku. To nisu verovatnoće;
veći logit označava veću ocenu klase. Predikcija je `argmax`, indeks najvećeg
logita. Ne dodaj `Softmax` pre `CrossEntropyLoss`.

## Batch, epoha, runda

**Batch** je mala grupa primera za jedan SGD korak. Za batch size 64 model
izračuna loss na najviše 64 slike, dobije gradijente i izmeni težine jednom.

**Lokalna epoha** je jedan prolazak kroz celu particiju jednog klijenta.
Za 2.000 primera i batch size 64 to su 32 batch-a: 31 pun i poslednji sa 16 slika.
Poslednji batch se ne odbacuje.

**Globalna runda** obuhvata lokalni trening svih klijenata i jedno spajanje
njihovih modela na serveru. Uz jednu lokalnu epohu svaki klijent radi 32
lokalna koraka, a server radi jednu agregaciju. To ne znači da globalni model
prolazi kroz istih 160 uzastopnih SGD koraka kao centralni model.

## Prati jednu rundu kroz fajlove

Počni od `run_federated` u `server.py`. Na početku runde postoji globalni
model, recimo sa težinama `w_t`.

Za prvog klijenta poziva se `local_train`. U `client.py` vidiš
`local_model = deepcopy(global_model)`. SGD menja samo tu lokalnu kopiju.
Funkcija vraća njene parametre i `len(dataset)`.

Drugi klijent opet dobija kopiju `global_model`, koji još uvek ima `w_t`.
Ne dobija rezultat prvog klijenta. Isto važi za sve ostale klijente.

Tek kada lista `updates` sadrži sve rezultate, server poziva `aggregate`.
Ta funkcija pravi nove tenzore sa ponderisanim prosekom. Zatim
`global_model.load_state_dict(...)` postavlja nove globalne težine `w_(t+1)`.

Na kraju se poziva `evaluate`. Parametri tada ostaju isti: nema `backward`
ni `optimizer.step`. Runda se završi beleženjem test metrika.

## Ručni primer agregacije

Posmatraj samo jedan parametar modela; isti račun se primenjuje na svaki
element svih matrica i vektora.

| Klijent | Broj primera | Lokalna vrednost parametra | Udeo u agregaciji |
| --- | --- | --- | --- |
| A | 100 | 2 | 0,25 |
| B | 300 | 10 | 0,75 |

Novi globalni parametar je `0,25 × 2 + 0,75 × 10 = 8`.
Običan prosek dao bi 6 i tretirao klijente kao da imaju jednak broj primera.
Za podrazumevanih pet jednakih particija svaki klijent dobija težinu 0,2.

Broj za ponderisanje je veličina lokalnog skupa `n_k`. Ne koristimo broj
batch-eva, accuracy klijenta ili proizvod `n_k × local_epochs`.

Sa jednim klijentom njegov udeo je 1, pa agregacija vraća njegove parametre.
Vraćene vrednosti su iste, ali imaju nezavisnu memoriju.

## Zašto je kopiranje toliko važno

`local_model = global_model` samo daje drugo ime istom objektu. Lokalni SGD
bi tako odmah promenio serverov model, a sledeći klijent bi krenuo sa već
izmenjenim težinama. Time bi se promenio algoritam.

Ni `dict(global_model.state_dict())` ne rešava problem: mapa je nova, ali
tenzori mogu deliti memoriju sa modelom. Zato postoje dva mesta kopiranja:

1. `deepcopy(global_model)` odvaja lokalni model od serverovog.
2. `detach().cpu().clone()` odvaja rezultat koji klijent vraća od lokalnog modela.

U `aggregate` se pravi novi akumulator. Dodavanje je in-place samo nad tim
novim tenzorom, bez menjanja tenzora bilo kog klijenta.

## Zašto nema BatchNorm-a

MLP ovde ima samo float težine i bias parametre. BatchNorm bi dodao i
running statistike i celobrojni brojač batch-eva. Za takvo stanje morali bismo
posebno da odlučimo šta se agregira i kako. Ovaj projekat izbegava tu dodatnu temu.

## Kako se računa evaluacija

Accuracy je broj tačnih predikcija podeljen ukupnim brojem test primera.
Loss je zbir grešaka svih test primera podeljen njihovim ukupnim brojem.

Primer: ako prvi batch ima 512 slika, a poslednji samo 16, njihovi prosečni
loss-evi ne treba da imaju jednaku težinu. Zato `evaluate` koristi loss sa
`reduction="sum"`, sabira i tek na kraju deli ukupnim brojem primera.

`model.eval()` bira režim evaluacije. `torch.no_grad()` isključuje praćenje
gradijenata. To su različite stvari. Funkcija posle merenja vraća prethodni
train/eval režim modela.

## Zašto centralni model može biti bolji

Centralni model ažurira jedan niz težina nad svim batch-evima. Kod FedAvg-a
više modela nezavisno napravi lokalne korake, pa se njihove završne težine
uproseče. Za nelinearan model i više lokalnih koraka ta putanja nije ista kao
centralni SGD, čak i kada svi ukupno obrade isti broj primera.

Jedan rezultat i jedan seed služe da proveriš implementaciju i vidiš ponašanje.
Ne predstavljaju opšti dokaz da jedan pristup uvek bolje radi.

## Pitanja za samoproveru

1. Šta je u ovom primeru server, a šta klijent?
2. Šta se čuva u `state_dict`, a šta se vraća iz `forward`?
3. Gde se tačno menjaju lokalne, a gde globalne težine?
4. Zašto drugi klijent ne treba da nastavi trening prvog?
5. Zašto za klijente sa 100 i 300 primera ne koristimo prosek 50% / 50%?
6. Zašto ne šaljemo samo lokalni loss serveru za agregaciju?
7. Šta se dešava kada postoji samo jedan klijent?
8. Da li test skup ikada učestvuje u `loss.backward()`?
9. Zašto jedan batch ne predstavlja jednu epohu?
10. Koja je razlika između 15 rundi sa jednom i sa dve lokalne epohe?
11. Zašto se početna accuracy prikazuje kao runda 0?
12. Kako da nacrtaš grafikon ako već imaš `results.csv`?

## Kratak odgovor koji treba da umeš da ispričaš

„Na početku runde server ima globalni model. Svih pet klijenata dobija
nezavisnu kopiju istih težina. Svaki radi SGD nad svojim disjunktnim lokalnim
podacima i vrati nove težine i broj primera. Server izračuna ponderisani
prosek, postavi ga kao sledeći globalni model i izmeri accuracy i loss na
odvojenom test skupu. Postupak ponavljamo 15 puta. Centralni baseline kreće
od istih početnih težina, ali direktno trenira nad celim train skupom.”
