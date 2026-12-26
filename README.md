# CameraSAE

Analisi dei camera token di VGGT mediante sparse autoencoder.

## Preparazione dei dati

Dalla radice del progetto, con Python 3.12 e uv, si possono scaricare tutti i dataset oppure selezionarne uno.

```bash
uv run scripts/download_datasets.py
uv run scripts/download_datasets.py --dataset co3d
uv run scripts/download_datasets.py --dataset uco3d
```

I dati sono in `dataset/`, esclusa da Git. Servono circa 68 GB per i download e altri 10 GB per l'estrazione di ETH3D e BlendedMVS. Installare **7-Zip** (`7zz` o `7z` nel PATH) prima del primo utilizzo degli archivi.

- **BlendedMVS** contiene 15 parti più il descrittore ZIP. Il loader estrae solo le immagini RGB senza maschera e le calibrazioni per vista.
- **ETH3D** include immagini DSLR undistorted e pose COLMAP in `cameras.txt` e `images.txt`. Il download esclude le scansioni laser.
- **CO3D** usa il subset ufficiale single-sequence e le annotazioni `frame_annotations.jgz`.
- **uCO3D** usa il subset di 52 video dal mirror Hugging Face. Ogni vista viene associata al fotogramma più vicino al timestamp annotato in `metadata.sqlite`.

I loader conservano gli archivi originali e riutilizzano la directory `unpacked/` alle esecuzioni successive.

## Estrazione

```bash
uv run camerasae extract
uv run camerasae extract --parameters src/parameters/collection/collect.yaml
```

La configurazione predefinita è [collect.yaml](src/parameters/collection/collect.yaml). Il comando espande il prodotto cartesiano delle liste, tranne `layers_number`. Con `parallel: true` tutte le run locali partono insieme, ciascuna con la propria istanza di VGGT-1B sul device configurato. Con `parallel: false` le run partono in sequenza. I worker usano `uv run --extra vggt`. Al primo utilizzo viene caricato il checkpoint `facebook/VGGT-1B` da Hugging Face.

`batch_size` conta le scene di cui il DataLoader raggruppa le annotazioni. Ogni forward usa una scena intera, senza frame di padding. In caso di memoria GPU insufficiente per una scena, il worker la registra in `failed_scenes.jsonl` e prosegue.

## Risultati

L'estrazione salva i token unicamente come `tokens.global.<layer>`. Scrive la configurazione risolta e un file per scena sotto `cache/VGGT/<dataset>/camera_global_layers_<indici>/`. La prima dimensione di ogni tensore segue l'ordine di `frame_id`. I metadata `dataset`, `scene`, `reference_frame`, `paths` e, per i video, `timestamps` permettono di risalire agli input. I percorsi sono relativi a `dataset_root`, i timestamp in secondi.

| Chiave | Contenuto |
| --- | --- |
| `tokens.global.<layer>` | 2048 valori, concatenazione frame e global dello stesso layer |
| `pred.pose_enc`, `pred.extrinsic`, `pred.intrinsic` | Predizioni finali della camera head |
| `gt.extrinsic` | Pose OpenCV world-to-camera del dataset |
| `gt.extrinsic_relative`, `gt.pose_enc` | Pose rispetto alla prima camera della scena e relativa codifica VGGT |
| `gt.intrinsic` | Intrinseci in pixel dopo resize e padding a 518 × 518 |

La ground truth mantiene la scala della ricostruzione SfM. Per confrontare le traslazioni con quelle predette, allineare la scala una sola volta sull'intera scena.

## Training SAE

```bash
uv run camerasae train
uv run camerasae train --parameters src/parameters/train/train.yaml
```

[train.yaml](src/parameters/train/train.yaml) addestra TopK e Matryoshka per ogni combinazione di layer e iperparametri.

- **TopK** seleziona i `k` valori più alti per token e poi applica ReLU ai valori selezionati. [Implementazione OpenAI](https://github.com/openai/sparse_autoencoder/blob/main/sparse_autoencoder/model.py#L806-L826)
- **Matryoshka** applica ReLU prima di selezionare fino a `batch_size × k` attivazioni positive nell'intero batch di training. Ricostruisce il token con ciascun prefisso del dizionario. In validazione e nell'atlante usa una soglia stimata durante il training e salvata nel checkpoint. La griglia tiene i `group_sizes` inferiori a `hidden_dim` e verifica che la loro somma sia uguale a `hidden_dim`. [Paper, §3.2 e appendice B](https://arxiv.org/html/2503.17547#S3.SS2)

L'atlante legge i checkpoint Matryoshka precedenti con il TopK per token usato per addestrarli. Le nuove run registrano `matryoshka_activation: batchtopk` in `config.yaml`.

Per esempio, con tre layer e un'unica architettura, questi parametri generano 12 run.

```yaml
hidden_dim: [4096, 8192]
k: [16, 32]
seed: 42
```

Le run che condividono cache e seed usano lo stesso split per scene di ciascun dataset (70% training, 15% validation, 15% test, con arrotondamento). Il test resta escluso dal caricamento. La normalizzazione e il bias iniziale dipendono solo dal training.

Nel training, `layers_type: global` usa l'intero vettore della cache `global` e `layers_type: local` usa la seconda metà dello stesso vettore, cioè il token del blocco global. `layers_type: [global, local]` addestra entrambe le varianti sulle stesse scene.

Ogni run salva `config.yaml`, `splits.json`, `history.csv` e `best.safetensors` nella propria cartella, ad esempio `checkpoints/VGGT/camera_global_layers_0_14_23/topk/layer_0/hidden_4096_k_16_seed_42/`. Altri iperparametri espressi come liste aggiungono nome e valore al percorso. Il launcher salta una configurazione se un tentativo con gli stessi parametri di training ha raggiunto il limite di epoche o l'early stopping e ha salvato il miglior checkpoint. Se deve rilanciarla e la cartella esiste già, il nuovo tentativo riceve il suffisso `_run_2`, `_run_3` e così via.

## ATLAS dei latenti

```bash
uv run --extra vggt camerasae atlas build
uv run --extra vggt camerasae atlas serve
```

Aprire [il visualizzatore locale](http://127.0.0.1:8080). Selezionare un SAE, uno split e un latente. La classifica mostra le coppie per intensità decrescente. **Scene diverse** conserva il massimo per scena. **Controesempio** mostra, se disponibile, il frame inattivo più vicino a B nell'ordine della stessa scena. **Rette epipolari** associa ogni punto colorato di A alla retta dello stesso colore in B.

VGGT ha elaborato l'intera scena. Ogni coppia associa il riferimento A al token di B in quel contesto multivista. Il grafico riporta la frazione di B con attivazione positiva su tutte le coppie dell'intervallo. Il numero di scene indica la copertura dell'intervallo. La scheda segnala i latenti attivi su B in meno di cinque scene.

Il comando `build` trova i checkpoint completati, accorpa i tentativi con pesi identici e salta i file già generati. Per una singola run usare `--checkpoint checkpoints/VGGT/.../hidden_8192_k_32_seed_42` con il percorso della cartella. Entrambi i comandi accettano `--parameters` e usano [atlas.yaml](src/parameters/atlas/atlas.yaml) di default. Il device automatico usa CUDA quando disponibile. Cambiare `out_dir` se si sostituiscono pesi o cache oppure si cambia lo split. Il test è escluso.

### Consultazione da Python

```python
import torch
from camerasae.atlas import Atlas

# Percorso della run relativo a checkpoints/, incluso l'eventuale suffisso _run_N.
run = "VGGT/camera_global_layers_0_14_23/topk/layer_14/hidden_8192_k_32_seed_42"
atlas = Atlas(run, split="train")
j = 4332
print(atlas.statistics(j))
print(atlas.top_pairs(j, n=8, distinct_scenes=True))
poses = atlas.geometry(j)  # Coppie attive ordinate per intensità
profile = atlas.profile(j, "gt.rotation_deg", torch.tensor([5, 15, 30, 60, 90]))
```

In `atlas/pairs/` gli ID delle coppie sono condivisi fra SAE dello stesso split. Il manifest `scenes.json` collega ciascuna scena al file originale della cache. Gli ID delle viste possono differire dalla posizione nella sequenza. Per i video il visualizzatore recupera timestamp e distorsione dalle annotazioni uCO3D.

Le colonne `gt.*` e `pred.*` distinguono annotazioni e predizioni. La direzione è quella del centro di B nel sistema OpenCV di A (destra, basso, avanti). La distanza è divisa per la mediana delle distanze positive della scena. L'orientamento epipolare è una media circolare modulo 180° su una griglia di nove punti. Le quantità geometriche indefinite sono `NaN` e vengono escluse dai rispettivi grafici.

Ogni run conserva un file SafeTensors per split. Per il latente `j`, la sezione `offsets[j]:offsets[j+1]` di `pair_ids` e `activations` contiene tutte le risposte positive su B. Le risposte su A usano `reference_offsets`, `reference_ids` (indici di scena) e `reference_activations`. Gli zeri sono impliciti. I prossimi esperimenti sono descritti in [TODO.md](TODO.md).

### Selettività automatica

Dopo aver costruito entrambi gli split, eseguire l'analisi e poi avviare il visualizzatore. Ripetere l'analisi se cambia il catalogo dei SAE, perché la correzione statistica è comune a tutte le run.

```bash
uv run --extra vggt camerasae atlas analyze
uv run --extra vggt camerasae atlas serve
```

In **Cerca in tutti i SAE** selezionare una proprietà e, facoltativamente, un layer. La scheda mostra le associazioni replicate, ordinate per AUROC di training. Le altre sono consultabili in **Altre proprietà e risultati esplorativi**. La ricerca usa sempre le annotazioni GT, anche quando si visualizzano le predizioni di VGGT nella galleria.

Il file `atlas/selectivity.csv` contiene una riga per associazione replicata. Ogni SAE conserva anche un file `selectivity.safetensors` con lo stato di tutti i latenti e i punteggi per quelli osservati in almeno uno split. Da Python usare `atlas.selectivity(j)` per leggere lo stato e la lista `effects`.

**Come leggere una AUROC.** Per ciascuna scena confrontiamo l'attivazione su un B con la proprietà e su un B senza. Una AUROC di 0,80 significa che il primo ha il valore maggiore nell'80% dei confronti, contando i pareggi come mezzo successo. Facciamo la media a pari peso fra scene con almeno tre esempi per classe. Le scene senza risposta contribuiscono 0,50. Per il supporto e il test dei segni contiamo soltanto le scene con AUROC diversa da 0,50.

- Le proprietà geometriche includono rotazioni relative, distanza normalizzata, direzioni con segno e assi (componente unitaria in valore assoluto ≥ 0,8), FoV e geometria epipolare. Per le rette richiediamo dispersione ≤ 0,25 e orientamento entro 15° dalla direzione indicata. I confronti entro scena escludono le coppie con direzione o orientamento epipolare indefiniti. Le definizioni complete sono in [selectivity.py](src/camerasae/selectivity.py).
- I controlli di contesto includono la posizione nella sequenza e il confronto tra A e ciascun B. Per il dataset confrontiamo scene diverse. Il punteggio binario indica se la frequenza su B supera la mediana delle frequenze di scena del training. Misuriamo la sua AUROC per un dataset contro gli altri, con test esatto di Fisher e supporto pari alla dimensione del gruppo minore.
- Per impostazione predefinita selezioniamo sul training le proprietà con AUROC ≥ 0,65 e supporto ≥ 5. In validation applichiamo un test dei segni unilaterale sulle scene informative, salvo il caso dataset. Correggiamo insieme tutti i valori p di validation dei candidati con Benjamini–Hochberg. Per la replica richiediamo q ≤ 0,05 e le stesse soglie di effetto e supporto. Un q assente indica una proprietà esclusa dalla selezione iniziale.

Un latente è `inactive` se non risponde mai su A o B nei due split. Lo stato `insufficient_evidence` indica che in almeno uno split né A né B raggiungono cinque scene attive. Gli altri stati sono `unexplained` se nessuna ipotesi supera i criteri, `context` se passano solo controlli di contesto e `geometry` se passa almeno una proprietà geometrica. Lo stesso latente può rispondere a più proprietà correlate. Questi risultati sono esplorativi, anche perché la validation è stata usata per selezionare i checkpoint. Il test rimane riservato.

## Test

```bash
uv run --extra vggt python -m unittest discover -s tests -v
```
