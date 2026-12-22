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

Ogni run salva la configurazione risolta e un file per scena sotto `cache/VGGT/<dataset>/camera_<tipo>_layers_<indici>/`. La prima dimensione di ogni tensore segue l'ordine di `frame_id`. I metadata `dataset`, `scene`, `reference_frame`, `paths` e, per i video, `timestamps` permettono di risalire agli input. I percorsi sono relativi a `dataset_root`, i timestamp in secondi.

| Chiave | Contenuto |
| --- | --- |
| `tokens.local.<layer>` | 1024 valori del blocco frame |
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

[train.yaml](src/parameters/train/train.yaml) avvia un [TopK SAE](https://github.com/openai/sparse_autoencoder/blob/main/sparse_autoencoder/model.py) per ciascun layer 0, 14 e 23. Ogni token seleziona fino a 32 feature su 8192. Per aggiungere tre run [Matryoshka](https://arxiv.org/abs/2503.17547), impostare `sae_type: [topk, matryoshka]`. Questa variante usa lo stesso TopK per token e media gli errori di ricostruzione dei dizionari annidati da 1024, 2048, 4096 e 8192 feature.

All'avvio la grid fissa l'elenco dei file presenti in cache. Il seed 42 determina lo split per scene di ciascun dataset (70% training, 15% validation, 15% test, con arrotondamento). Ogni SAE aggrega i token del proprio layer sui quattro dataset. Il test resta escluso dal caricamento. La normalizzazione e il bias iniziale dipendono solo dal training.

Il training dura fino a 100 epoche. Dopo 10 epoche di warmup lineare, 5 epoche consecutive senza miglioramenti in validation fermano la run. In `checkpoints/VGGT/<raccolta>/<sae_type>/layer_<indice>/` si trovano `config.yaml`, `splits.json`, `history.csv` e il checkpoint con la loss di validation più bassa, `best.safetensors`.

## Test

```bash
uv run --extra vggt python -m unittest discover -s tests -v
```
