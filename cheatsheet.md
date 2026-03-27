# ML Cheatsheet – PyTorch, Pandas, NumPy, Sklearn, CNN

---

## Prehľad workflow (od dát po natrénovaný model)

```
1. Načítaj dáta          pd.read_csv()
        ↓
2. Preskúmaj             df.head(), df.info(), df.isnull().sum()
        ↓
3. Vyber X a y           df[cols].values.astype("float32")
        ↓
4. Zakóduj labely        string → int → one-hot
        ↓
5. Rozdeľ dáta           train_test_split(..., stratify=y)
        ↓
6. Štandardizuj          mu/sigma z train; aplikuj na train+val+test
        ↓
7. Vytvor DataLoader     TensorDataset → DataLoader
        ↓
8. Definuj model         class Model(nn.Module)
        ↓
9. Trénuj                forward → loss → backward → opt.step()
        ↓
10. Vyhodnoť             accuracy, loss na val/test sade
```

---

## Pandas

| Funkcia | Popis |
|---|---|
| `pd.read_csv("file.csv")` | Načíta CSV do DataFrame |
| `df.head(n)` | Prvých n riadkov (default 5) |
| `df.tail(n)` | Posledných n riadkov |
| `df.info()` | Typy stĺpcov, počet non-null hodnôt |
| `df.describe()` | Štatistiky (mean, std, min, max...) |
| `df.shape` | Tvar `(riadky, stĺpce)` |
| `df.columns` | Zoznam názvov stĺpcov |
| `df.isnull().sum()` | Počet chýbajúcich hodnôt v každom stĺpci |
| `df[["col1","col2"]]` | Výber stĺpcov |
| `df["col"].unique()` | Unikátne hodnoty v stĺpci |
| `df["col"].value_counts()` | Počet výskytov každej hodnoty |
| `df[cols].values` | Prevod na NumPy pole |
| `df[cols].values.astype("float32")` | Prevod na float32 NumPy pole |

---

## NumPy

| Funkcia | Popis |
|---|---|
| `np.array([...], dtype=np.int64)` | Vytvorí pole so zadaným typom |
| `np.unique(arr)` | Unikátne hodnoty; `return_counts=True` aj počty |
| `np.zeros((n, m))` | Pole núl tvaru (n, m) |
| `np.linspace(a, b, n)` | n rovnomerne rozdelených bodov od a po b |
| `arr.mean(axis=0)` | Priemer pozdĺž osi (0 = po stĺpcoch) |
| `arr.std(axis=0)` | Smerodajná odchýlka pozdĺž osi |
| `arr.shape` | Tvar poľa |
| `arr.reshape(-1)` | Rozbalí na 1D |
| `np.argmax(arr)` | Index maximálnej hodnoty |
| `np.random.seed(42)` | Nastaví semienko náhodnosti |
| `np.vectorize(fn)(arr)` | Aplikuje skalárnu funkciu na celé pole |
| `np.trapz(y, x)` | Numerická integrácia (plocha pod krivkou – AUC) |

---

## Sklearn

| Funkcia | Popis |
|---|---|
| `train_test_split(X, y, test_size=n, random_state=SEED, stratify=y)` | Rozdelí dáta; `stratify` zachová pomer tried |

**Typický 3-cestný split (train/val/test):**
```python
# Krok 1: odlož test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=n_test, random_state=SEED, stratify=y)

# Krok 2: z temp odlož val
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=n_val, random_state=SEED, stratify=y_temp)
```

---

## PyTorch – Základy

| Kód | Popis |
|---|---|
| `torch.tensor(arr, dtype=torch.float32)` | NumPy → Tensor |
| `torch.manual_seed(42)` | Nastaví semienko |
| `torch.device("cuda" if torch.cuda.is_available() else "cpu")` | Vyberie GPU/CPU |
| `tensor.to(device)` | Presunie tensor na device |
| `tensor.shape` | Tvar tenzora |
| `tensor.item()` | Scalar tensor → Python číslo |
| `tensor.numpy()` | Tensor → NumPy (len CPU) |
| `tensor.detach()` | Odpojí od grafu (pre uloženie stavu) |
| `torch.no_grad()` | Blok bez výpočtu gradientov (val/test) |
| `torch.argmax(t, dim=1)` | Index maxima pozdĺž dimenzie |
| `torch.zeros(n, m)` | Nulový tensor tvaru (n, m) |

---

## torch.nn – Vrstvy a moduly

| Trieda | Popis |
|---|---|
| `nn.Linear(in, out)` | Plne prepojená vrstva: `y = xW^T + b` |
| `nn.ReLU()` | Aktivácia: `max(0, x)` |
| `nn.Sigmoid()` | Aktivácia: `1 / (1 + e^-x)`, výstup v (0,1) |
| `nn.Flatten()` | Rozbalí vstup: `[B,1,28,28]` → `[B,784]` |
| `nn.Sequential(...)` | Reťazí vrstvy za sebou |
| `nn.Conv2d(in_ch, out_ch, kernel_size, stride=1, padding=0)` | 2D konvolučná vrstva |
| `nn.MaxPool2d(kernel_size, stride=None)` | Max pooling – downsampling výberom maxima |
| `nn.Dropout(p=0.5)` | Náhodné vypnutie neurónov počas tréningu (regularizácia) |
| `nn.BatchNorm2d(num_features)` | Normalizácia aktivácií po konvolučnej vrstve |
| `nn.MSELoss()` | Mean Squared Error strata |
| `nn.BCEWithLogitsLoss()` | Binárna cross-entropy (vstup: logit, nie sigmoid!) |
| `nn.CrossEntropyLoss()` | Multi-class cross-entropy (vstup: logit, target: int) |

**Šablóna MLP modelu:**
```python
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)  # vráti logity

model = MLP().to(device)
```

**Šablóna CNN modelu:**
```python
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(   # konvolučná časť
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),              # 28×28 → 14×14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),              # 14×14 → 7×7
        )
        self.classifier = nn.Sequential( # klasifikačná časť
            nn.Flatten(),                 # 32×7×7 = 1568
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(p=0.3),            # voliteľné – zabraňuje overfittingu
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)        # vráti logity

model = CNN().to(device)
```

**Počet parametrov:**
```python
sum(p.numel() for p in model.parameters())
```

---

## torch.nn.functional (F)

| Funkcia | Popis |
|---|---|
| `F.softmax(logits, dim=1)` | Logity → pravdepodobnosti (súčet = 1) |
| `F.log_softmax(logits, dim=1)` | Log pravdepodobnosti (stabilnejší výpočet) |
| `F.sigmoid(logit)` | Logit → pravdepodobnosť v (0,1) |
| `F.one_hot(y_int, num_classes=K).float()` | Integer label → one-hot vektor |
| `F.relu(x)` | ReLU aktivácia |
| `F.conv2d(x, weight, padding=1)` | Ručná aplikácia filtra (weight tvar: `[out,in,H,W]`) |
| `F.max_pool2d(x, kernel_size=2)` | Max pooling (funkcionálna verzia) |

---

## DataLoader

```python
from torch.utils.data import TensorDataset, DataLoader, random_split

# Vytvor dataset
ds = TensorDataset(X_tensor, y_oh_tensor, y_int_tensor)

# Rozdeľ (alternatíva k sklearn)
train_ds, val_ds = random_split(ds, [n_train, n_val],
                                 generator=torch.Generator().manual_seed(42))

# Vytvor loader
train_loader = DataLoader(ds, batch_size=32, shuffle=True)
val_loader   = DataLoader(ds, batch_size=32, shuffle=False)
# shuffle=True  → len pri tréningu (zabraňuje učeniu sa poradia)
# shuffle=False → pri val/test (výsledok musí byť deterministický)
```

**Iterácia cez loader:**
```python
for X_batch, y_oh_batch, y_int_batch in loader:
    X_batch = X_batch.to(device)
    ...
```

---

## Torchvision

```python
import torchvision
from torchvision import transforms

transform = transforms.ToTensor()  # PIL obrázok → tensor [1,28,28], hodnoty [0,1]

dataset = torchvision.datasets.MNIST(
    root='./data', train=True, download=True, transform=transform)
```

---

## CNN – výpočet tvaru tenzora

**Vzorec pre výstupnú veľkosť po Conv2d:**
$$\text{výstup} = \left\lfloor \frac{\text{vstup} - \text{kernel} + 2 \times \text{padding}}{\text{stride}} \right\rfloor + 1$$

| Operácia | Vstup | Výstup |
|---|---|---|
| `Conv2d(1, 16, 3, padding=1)` | `[B, 1, 28, 28]` | `[B, 16, 28, 28]` |
| `Conv2d(1, 16, 3, padding=0)` | `[B, 1, 28, 28]` | `[B, 16, 26, 26]` |
| `MaxPool2d(2)` | `[B, 16, 28, 28]` | `[B, 16, 14, 14]` |
| `Flatten()` | `[B, 32, 7, 7]` | `[B, 1568]` |

**Počet parametrov jedného Conv2d filtra:**
$$(k \times k \times \text{in\_channels} + 1) \times \text{out\_channels}$$

Napr. `Conv2d(1, 16, 3)`: $(3 \times 3 \times 1 + 1) \times 16 = \mathbf{160}$ parametrov

**Rýchly prehľad – padding a zachovanie veľkosti:**
```
kernel=3, padding=1  →  výstup = vstup   (zachová)
kernel=3, padding=0  →  výstup = vstup - 2
kernel=5, padding=2  →  výstup = vstup   (zachová)
MaxPool2d(2)         →  výstup = vstup / 2
```

**Vizualizácia filtrov a feature máp:**
```python
# Filtre 1. vrstvy (tvar: [out_ch, in_ch, H, W])
weights = model.features[0].weight.detach().cpu()

# Aktivácie po 1. Conv+ReLU
with torch.no_grad():
    fmaps = F.relu(model.features[0](x_in))  # [1, 16, 28, 28]
```

---

## Tréningová slučka – šablóna

```python
opt      = torch.optim.Adam(model.parameters(), lr=1e-3)
# alebo:
opt      = torch.optim.SGD(model.parameters(), lr=0.05)
criterion = nn.CrossEntropyLoss()

def run_epoch(loader, training: bool):
    model.train(training)          # prepne model.train() / model.eval()
    total_loss, correct, total = 0.0, 0, 0

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for X, y in loader:
            X, y = X.to(device), y.to(device)

            if training:
                opt.zero_grad()        # 1. vynuluj gradienty

            logits = model(X)          # 2. forward pass
            loss   = criterion(logits, y)  # 3. vypočítaj stratu

            if training:
                loss.backward()        # 4. spätná propagácia
                opt.step()             # 5. aktualizuj váhy

            total_loss += loss.item() * X.size(0)
            correct    += (logits.argmax(1) == y).sum().item()
            total      += X.size(0)

    return total_loss / total, correct / total

for epoch in range(1, epochs + 1):
    tr_loss, tr_acc = run_epoch(train_loader, training=True)
    va_loss, va_acc = run_epoch(val_loader,   training=False)
```

---

## Early Stopping – šablóna

```python
patience   = 10
best_val   = float("inf")
pat        = 0
best_state = None

# v tréningová slučke:
if va_loss < best_val - 1e-6:
    best_val   = va_loss
    pat        = 0
    best_state = {k: v.detach().cpu().clone()
                  for k, v in model.state_dict().items()}
else:
    pat += 1
    if pat >= patience:
        print("Early stopping.")
        break

# po skončení slučky:
if best_state:
    model.load_state_dict(best_state)
```

---

## Stratové funkcie – kedy ktorú?

| Úloha | Strata | Výstup modelu | Target |
|---|---|---|---|
| Regresia | `nn.MSELoss()` | reálne číslo | reálne číslo |
| Binárna klasifikácia | `nn.BCEWithLogitsLoss()` | 1 logit | float 0.0 / 1.0 |
| Multi-class klasifikácia | `nn.CrossEntropyLoss()` | K logitov | integer 0..K-1 |
| Multi-class (ručne) | cross-entropy z one-hot | K logitov | one-hot float |

**BCE – dôležité:**
```python
criterion = nn.BCEWithLogitsLoss()
# Model NEVRÁCA sigmoid – BCEWithLogitsLoss ho aplikuje interne
logit  = model(X)                   # tvar [B, 1]
y_bin  = y_int.float().unsqueeze(1) # tvar [B, 1], hodnoty 0.0 / 1.0
loss   = criterion(logit, y_bin)

# Predikcia triedy:
prob  = torch.sigmoid(logit)
pred  = (prob >= 0.5).long()
```

**Cross-entropy ručne (z one-hot):**
```python
log_probs = F.log_softmax(logits, dim=1)
loss      = -(y_onehot * log_probs).sum(dim=1).mean()
```

---

## Optimizéry

| Optimizér | Kedy použiť |
|---|---|
| `torch.optim.SGD(params, lr=0.05)` | Jednoduchý, predvídateľný. Dobre na malé siete / Iris |
| `torch.optim.Adam(params, lr=1e-3)` | Adaptívny lr, konverguje rýchlejšie. Dobre na MNIST a väčšie siete |

---

## Štandardizácia – pravidlá

```python
# ✅ Správne: fit iba na train
mu    = X_train.mean(axis=0, keepdims=True)
sigma = X_train.std(axis=0, keepdims=True) + 1e-6

X_train_s = (X_train - mu) / sigma   # fit + transform
X_val_s   = (X_val   - mu) / sigma   # iba transform
X_test_s  = (X_test  - mu) / sigma   # iba transform

# ❌ Chyba: fit na celom datasete (data leakage!)
mu = X_all.mean(axis=0)   # test dáta "unikajú" do tréningu
```

---

## Kódovanie labelov

```python
classes      = sorted(np.unique(y_raw).tolist())   # zoradenie = konzistentné mapovanie
class_to_idx = {c: i for i, c in enumerate(classes)}
idx_to_class = {i: c for c, i in class_to_idx.items()}

y_int   = np.array([class_to_idx[c] for c in y_raw], dtype=np.int64)
y_int_t = torch.tensor(y_int, dtype=torch.long)
y_oh_t  = F.one_hot(y_int_t, num_classes=len(classes)).float()
```

---

## Kľúčové pojmy

| Pojem | Vysvetlenie |
|---|---|
| **Logit** | Surový výstup siete pred aktiváciou (softmax/sigmoid) |
| **Softmax** | Prevedie K logitov na pravdepodobnosti: súčet = 1 |
| **Sigmoid** | Prevedie 1 logit na pravdepodobnosť v (0,1) |
| **One-hot** | Vektor s jednou `1` na pozícii triedy, ostatné `0` |
| **Gradient** | Smer a strmosť svahu stratovej funkcie |
| **Backpropagation** | Výpočet gradientov spätným chodom cez sieť |
| **Epocha** | 1 kompletný prechod cez celý tréningový dataset |
| **Batch** | Podmnožina dát spracovaná naraz |
| **Learning rate (lr)** | Veľkosť kroku pri aktualizácii váh |
| **Overfitting** | Model sa naučil trénovacie dáta naspamäť – val_acc << train_acc |
| **Underfitting** | Model sa nenaučil ani trénovacie dáta – oboje nízke |
| **Early stopping** | Zastavenie tréningu pri stagnácii val_loss |
| **Stratifikácia** | Split zachovávajúci pomer tried v každej časti |
| **Data leakage** | Únik informácií z val/test do trénovania (chyba!) |
| **TP/TN/FP/FN** | True/False Positive/Negative – typy klasifikačných výsledkov |
| **Precision** | Z predikovaných pozitív, koľko bolo správnych: TP/(TP+FP) |
| **Recall** | Z reálnych pozitív, koľko sme zachytili: TP/(TP+FN) |
| **F1** | Harmonický priemer Precision a Recall |
| **AUC** | Plocha pod ROC krivkou; 1.0 = perfektný, 0.5 = náhodný model |
| **Filter / kernel** | Malá matica váh (napr. 3×3) posúvajúca sa po obrázku |
| **Feature mapa** | Výstup jedného filtra – zvýrazňuje konkrétny vzor v obrázku |
| **Konvolúcia** | Skalárny súčin filtra s každou pozíciou vstupu |
| **Stride** | Krok posunu filtra (stride=2 → každý druhý pixel → menší výstup) |
| **Padding** | Nuly pridané okolo okraja vstupu (padding=1 zachová veľkosť pri kernel=3) |
| **Max pooling** | Downsampling: z každého okna vyberie maximum (redukuje priestorové rozmery) |
| **Receptívne pole** | Oblasť vstupného obrázka, ktorú „vidí" jeden neurón |
| **Zdieľanie parametrov** | Rovnaký filter použitý na celý obrázok → oveľa menej parametrov ako MLP |
| **in_channels / out_channels** | Počet vstupných kanálov (1=grayscale, 3=RGB) / počet filtrov |
| **Dropout** | Počas tréningu náhodne vypína neuróny – zabraňuje overfittingu |
| **Posunová invariantnosť** | CNN rozpozná vzor kdekoľvek v obrázku (vďaka zdieľaniu váh) |

---

## Rýchla diagnostika tréningu

| Situácia | Čo sa deje | Čo skúsiť |
|---|---|---|
| train_loss klesá, val_loss rastie | Overfitting | Early stopping, Dropout, menší model, viac dát |
| Oboje klesajú súbežne | Zdravý tréning | Pokračuj |
| Oboje neklasajú (ploché od začiatku) | lr príliš malé alebo chyba v kóde | Zvýš lr, skontroluj gradienty |
| Loss exploduje / NaN | lr príliš veľké | Zmenši lr |
| val_acc > train_acc | Tréning ešte neskončil (underfitting) | Viac epoch, väčší model |
| train_acc ≈ val_acc ≈ nízke | Underfitting | Väčší model, iná architektúra |
| CNN konverguje pomaly | Možno zlý lr alebo chýba BatchNorm | Skús Adam lr=1e-3, pridaj BatchNorm2d |
| Chyba tvaru pri Flatten → Linear | Nesprávna veľkosť Linear vstupu | Vypočítaj: C × H × W po poslednom Pool |
