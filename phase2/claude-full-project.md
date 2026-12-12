# Roll Replay: pasada completa del proyecto (v4 pasos 0–4 y revisión lógica)

- **Fecha:** 2026-12-11.
- **Dónde:** `repo/`, con la venv `repo/.venv`.
- **Sin** GPU, Kaggle, push ni cambios en las cifras publicadas de los README.
- **Copias para comparar:** `repo/` no es un checkout de git, así que se guardaron dos copias antes de tocar nada:
  - `.work-v4/baseline`: estado original de `phase2/src`, configs y tests;
  - `.work-v4/baseline-full`: el resto del repo, copiado antes de la pasada completa.

## 1. Resumen

| Bloque | Estado |
|---|---|
| Paso 0 (métrica + B10) | Hecho y verificado. B10 ya estaba arreglado; ahora tiene tests que fallan con el código viejo y pasan con el nuevo |
| Paso 1 (pose v2) | Hecho. **val `macro_f1_present` 0,7548** (corte ≥ 0,58, aprobado). `all18` 0,5871, `sink_rate` 5,4 % |
| Paso 2 (temporal) | Implementado y con tests. **Entrenamiento incompleto:** el sistema lo detuvo en la época 9 de 30 por falta de memoria de la máquina. Parcial: 0,7394 en la época 8. No se relanzó |
| Paso 3 (imagen recortada) | Código listo para Kaggle y con tests en CPU con modelos mínimos. No entrenado |
| Paso 4 (fusión tardía) | Código listo (opción A) y con tests. No ejecutado |
| Issues de GitHub | 7 borradores + `index.md` en `phase2/github-issues/`, actualizados con estos resultados |
| Revisión lógica | Bugs arreglados en `infer.py`, `app.py`, `track.py` (casos límite), `evaluate.py` y `ensemble.py` (rutas nuevas). Propuestas abajo |
| Tests | **105 passed** (36 originales + 58 nuevos de phase2 + 11 nuevos de Phase 1). Ruff limpio con la misma invocación que CI |

## 2. Resultados de entrenamiento (CPU, val; test sin tocar)

### Paso 1: `pose_v2.py`, `configs/train_pose_mlp_v2.yaml`
- **Cifras:** mejor época 48 de 60; `macro_f1_present` **0,7548** (última época 0,7525), `macro_f1_all18` 0,5871, `sink_rate` 0,054, accuracy 0,7772. Unos 24 s por época.
- **Comparación:** el mejor modelo anterior (híbrido v1) tenía 0,4457. **El objetivo de 0,70 ya se supera en val solo con pose y un frame.**
- **F1 más bajos:** half_guard1 0,574, takedown2 0,579 y side_control1/2 ~0,66.
- **Cautelas:**
  - es una sola semilla;
  - val tiene entre 1 y 6 episodios por clase;
  - test no está evaluado: se hará una sola vez, al final.

### Paso 2: `pose_temporal.py`, `configs/train_pose_temporal.yaml` (TCN)
- **Evolución de `macro_f1_present` por época:** 0,588 / 0,672 / 0,702 / 0,700 / 0,717 / 0,736 / 0,721 / **0,739** / 0,738. Unos 41 s por época.
- **A igualdad de épocas va por delante del paso 1** (0,69–0,70 en las épocas 5–9).
- **Parada:** el run lo detuvo Claude Code en la época 9 por memoria. La máquina tenía ~5,5 GB ocupados por procesos ajenos y ~1,5 GB disponibles. **No es un resultado y no se relanzó**, como se indicó.
- **Checkpoint parcial:** `runs/pose_temporal/best.pt` (época 8).
- **Para relanzar:**
  ```
  cd repo/phase2 && PYTHONPATH=src ../.venv/bin/python -m phase2.pose_temporal \
      --config configs/train_pose_temporal.yaml \
      --annotations ../../phase2/annotations.json --out-dir runs/pose_temporal
  ```
- **Al terminar, `summary.json` informa** `raw`, media móvil de 9 y de 15 frames, y HMM-Viterbi con transiciones estimadas solo en train.

## 3. Cambios por fichero

### Phase 2: código (`repo/phase2/src/phase2/`)

**`evaluate.py`**
- Funciones del paso 0: `macro_f1_metrics`, `rounded_metrics` y `legacy_macro_f1`.
- Nueva `split_probabilities`, que encamina cualquier checkpoint: imagen, híbrido, recorte, pose_mlp, pose_mlp_v2, pose_tcn y pose_bigru.
- Nuevas `split_metrics` y `write_split_reports`.
- `evaluate_checkpoint` usa todo lo anterior y ya **evalúa modelos de solo pose sin imágenes**: `--images-root` es opcional y da un error claro si una imagen hace falta.
- Antes, un checkpoint de pose fallaba.

**`train.py`**
- Paso 0: early stopping sobre `macro_f1_present` y métricas en MLflow.
- B10: `--resume`.
- Nuevas opciones `data.crop` (`CropDataset`) y `training.freeze_bn` (`_set_batchnorm_eval`, B11). Ambas están desactivadas por defecto, así que v1–v3 no cambian.

**`data.py`** (solo funciones nuevas; v1–v3 sin tocar)
- Pose v2:
  - `normalize_pose_pair` con suelo de escala `MIN_SCALE_DIAG_RATIO = 0,1`, medido en los datos;
  - `normalized_pose_features`, `augment_pose`, `PoseV2Dataset`, `symmetric_class_weights`;
  - `pose_v2_worker_init_fn`: semilla de RNG por worker; sin ella, los workers repetirían las augmentaciones.
- Paso 3:
  - `crop_box`: cuadrado alrededor de los dos atletas con un 20 % de margen. Si no hay keypoints utilizables, o si caen fuera de la imagen (B12), usa el frame completo rellenado a cuadrado;
  - `build_crop_transforms`: sin RandAugment y sin saturación;
  - `CropDataset`.

**`model.py`**
- `PoseMLPv2`, `PoseTCN` (kernel 3, dilataciones 1/2/4) y `PoseBiGRU`, con sus constructores.
- `load_checkpoint` reconstruye `pose_mlp_v2`, `pose_tcn` y `pose_bigru`.

**`pose_v2.py`** (nuevo): entrenamiento del paso 1.

**`pose_temporal.py`** (nuevo)
- Secuencias por stream y segmento (hueco > 5 frames). Las ventanas nunca cruzan streams ni usan otras vistas, que sería fuga.
- Features y augmentación vectorizadas en torch y coherentes por ventana: intercambio, flip y afín por ventana; ruido por frame.
- Suavizado con media móvil y HMM-Viterbi.

**`ensemble.py`**
- Miembros de solo pose y de recorte, además de los de antes.
- `fusion: log_linear` (log p = Σ wᵢ log pᵢ).
- `--search-weight`: busca w en una rejilla, solo en validación; **se rechaza en test**.
- Guarda las probabilidades por miembro (`.npz`), para fijar w y evaluar test una sola vez sin recalcular.
- Se mantiene la pasada compartida de imágenes de v1–v3 (`mean_prob` por defecto): mismas firmas y mismos tests.

**`infer.py`**
- **Bugs arreglados:**
  - una imagen RGBA o en escala de grises (subida PNG en Gradio) rompía la normalización: ahora se convierte siempre a RGB;
  - un checkpoint híbrido fallaba porque se llamaba `model(tensor)` sin pose: ahora acepta `pose1`/`pose2` y usa el scaler guardado en el checkpoint. Sin poses aplica la convención de entrenamiento para poses ausentes;
  - el modelo se recargaba en cada petición: ahora va en caché, con el mtime en la clave para que un checkpoint reemplazado se recargue.
- **Además:**
  - recorte automático para los checkpoints de recorte;
  - error claro para los checkpoints de solo pose.
- La salida para modelos de imagen no cambia.

**`pose_baseline.py`**
- Selección y métricas con `macro_f1_present`, `all18` y `sink_rate`. Se mantiene el número legacy.

### Phase 2: configs nuevas (`repo/phase2/configs/`)
`train_pose_mlp_v2.yaml`, `train_pose_temporal.yaml`, `train_crop_efficientnet_b0.yaml` y `fusion_pose_crop.yaml`.

### Phase 2: app (`repo/phase2/app/app.py`)
- Enviar el formulario sin imagen daba un `AttributeError`. Ahora muestra el mensaje "Upload a frame first."

### Phase 1 (`repo/src/track.py`): sin cambios de comportamiento ni de valores por defecto
- **Casos límite:**
  - un vídeo con ancho o alto 0 en los metadatos daba `ZeroDivisionError`: ahora sale con un mensaje claro;
  - si el `VideoWriter` no se puede abrir, antes no se escribía nada y no avisaba: ahora sale con un mensaje claro.
- **Refactor:** `select_athletes()` es una función pura con la misma lógica de antes, para poder probarla.
- **Lint:** la variable sin usar `y1` pasa a `_y1`, y el script tiene ahora bit de ejecución, porque ya tenía shebang.
- **No se ejecutó el harness** (`exp/run_exp.sh`) por falta de memoria, aunque ninguno de estos cambios altera la salida con vídeos válidos.
  - Las salidas publicadas (`examples/stats_*.json`) son idénticas byte a byte a `out/exp/s640-ulttrack`.
  - Verificación propuesta:
    ```
    exp/run_exp.sh s640-ulttrack-v4check yolo11s.pt trackers/ultralytics_tracker.yaml 640 0.3
    ```
    y después `cmp` de cada `stats_*.json` contra `examples/`.

### Tests
- **Nuevos en `phase2/tests/`:**
  - `test_metrics.py` (4);
  - `test_pose_v2.py` (20);
  - `test_train_resume.py` (2: B10; fallan con el código anterior);
  - `test_pose_temporal.py` (13, entre ellos que las features torch coinciden con las de numpy y el campo receptivo de la TCN);
  - `test_crop_fusion.py` (19: recortes, `freeze_bn`, evaluación de solo pose, fusión y búsqueda de w, y robustez de `infer`).
- **Nuevo `repo/tests/test_track.py`** (11): funciones puras de Phase 1, sin vídeo ni YOLO.
- **Resultado:** `pytest phase2/tests tests` → **105 passed**. `ruff check phase2/src phase2/tests phase2/app src tests` → limpio.
- **Ruff depende del directorio:**
  - desde `phase2/` clasifica `phase2` como módulo propio y pide otro orden de imports en los tests;
  - desde la raíz, que es como lo ejecuta CI, los tests originales ya estaban limpios;
  - al principio se "arreglaron" desde `phase2/`, lo que rompía el criterio de CI; se corrigió y los 4 tests originales vuelven a ser idénticos byte a byte al baseline.

### Issues (`phase2/github-issues/`)
- Hay 7 borradores e `index.md`.
- B10 no tiene issue propio (está arreglado); se recoge en el `02`.
- La épica `01` indica que el paso 1 ya supera 0,70 en val.

## 4. Hallazgos durante la implementación

- **Escala de la pose:** con el torso en escorzo, la normalización por torso llevaba 224 frames a coordenadas de hasta ~119 unidades. El suelo de 0,1 × la diagonal lo limita a 6,6.
- **Campo receptivo de la TCN:** con kernel 3 y dilataciones 1/2/4 (lo del plan), el frame central de una ventana de 16 ve los desplazamientos −7..+7. El frame 0 queda fuera. Está documentado y probado; con dilataciones 1/2/4/8 se cubriría.
- **`/tmp`:** no estaba lleno (4 KB usados). Se usó `.work-v4/tmp` de todos modos.

## 5. Propuestas (no aplicadas: cambian comportamiento, cifras o infraestructura)

1. **Relanzar el paso 2** cuando haya memoria (comando arriba). Probar también `pose_bigru` y las dilataciones 1/2/4/8. Elegir solo con val.
2. **Volver a puntuar el pose-MLP v1** con la métrica corregida (`python -m phase2.pose_baseline`). Quedó pendiente por la memoria.
3. **Semillas:** repetir el paso 1 con 2 o 3 semillas para estimar la varianza antes de dar 0,75 por bueno.
4. **Test, una sola vez, al final:** `python -m phase2.evaluate --checkpoint runs/pose_mlp_v2/best.pt --split test`. Ya no necesita imágenes.
5. **Phase 1, distancia en los huecos:** si un atleta desaparece y reaparece, `distance_px` suma el salto entre la última y la nueva posición, y el suavizado mezcla puntos de antes del hueco. Cambiarlo altera las cifras publicadas, así que habría que medir antes y después con el harness y decidir si se actualiza el README.
6. **Docker:** `.dockerignore` excluye `*.pt`, así que `weights/best.pt` nunca entra en la imagen, aunque el Dockerfile dice que va ahí. Además, el comentario dice "exits with a clear error", pero la app arranca y descarga del Hub, o da el error en la primera predicción. Hay que decidir cuál es la intención: `!weights/best.pt` o corregir el comentario.
7. **CI:** añadir un job que ejecute `tests/` (Phase 1). Solo necesita `opencv-python-headless`, `numpy` y `pytest`, no ultralytics.
8. **Ruff:** añadir un `pyproject.toml` con `known-first-party = ["phase2"]`, para que el resultado no dependa del directorio desde el que se lanza.
9. **Voto de 6 frames** (`evaluate.majority_vote_6frame`): las ventanas pueden cruzar huecos de frames dentro de un stream. Para las cifras nuevas conviene cortar por segmento, como en el paso 2. No se cambió porque altera métricas ya publicadas.
10. **Velocidad del paso 1:** la augmentación por muestra en numpy cuesta ~24 s por época. Se puede reutilizar la versión vectorizada de `pose_temporal.py` (T = 1).
11. **`phase2/README.md`:** documentar los módulos v4 (`pose_v2`, `pose_temporal`, crop, fusión) sin tocar las cifras publicadas.

## 6. Qué no se hizo y por qué

- **Paso 2 completo, re-puntuación del pose-MLP v1 y harness de Phase 1:** la máquina se quedó sin memoria por procesos ajenos, y Claude Code indicó no relanzar.
- **Entrenamiento de los pasos 3 y 4:** requieren GPU y Kaggle; están fuera del alcance acordado.
- **`AGENTS.md`:** no es escribible (EPERM).

## 7. Actualización (2026-12-12)

### Memoria del paso 2: causa y arreglo
- **Medición por etapas (RSS del proceso):**
  - imports: 406 MB;
  - `annotations.json` cargado: 1 086 MB (pico de 1 307 MB al parsear);
  - secuencias construidas: 1 126 MB;
  - sin las anotaciones: 706 MB;
  - 20 pasos de train más validación: +74 MB.
- **Las ventanas no eran el problema.** Lo era mantener vivos durante todo el entrenamiento los ~420 MB de dicts de anotaciones (`entries`, `splits` y `PoseSequences.entries`).
- **Arreglo en `pose_temporal.py`:**
  - `PoseSequences` guarda solo arrays compactos (nombres, frames);
  - tras construir las secuencias y los pesos se liberan las anotaciones (`gc` + `malloc_trim`);
  - cada época registra el RSS y el pico.
- **Verificado:** el run nuevo da exactamente las mismas cifras por época que el interrumpido (épocas 1–9 idénticas) y se mantuvo estable entre 710 y 890 MB durante las 30 épocas.
- **Tests:** se añadieron 2 aserciones al test de secuencias. El run interrumpido se conserva en `runs/pose_temporal_killed_ep9/`.

### Resultados
- **Paso 2 (TCN):** mejor época 20 de 30; val `macro_f1_present` **0,7708** sin post-proceso, 0,7879 con media móvil de 15 frames y **0,8028 con HMM-Viterbi**. `all18` 0,5995 → 0,6244 y `sink_rate` 0,030 → 0,025. Detalle por clase en `claude-v4-step01.md`.
- **Pose-MLP v1 vuelto a puntuar:** `macro_f1_present` **0,6353**. Reproduce el run publicado: 0,4941 en la métrica legacy, accuracy 0,6651, época 20.

### Documentación para el push
- `repo/phase2/README.md`, sección de resultados:
  - se rellenó la fila del ensemble (0,3447, voto 0,3473);
  - nueva subsección v4 con el encuadre de la métrica corregida, el paso 1 (0,7548; época 48; accuracy 0,7772; sink 0,054), el paso 2 y el ensemble corregido (0,4431).
  - No se cambió ninguna otra cifra publicada.
- Copiados en `repo/phase2/`: `claude-review-v3.md`, `claude-v4-step01.md` y `claude-full-project.md`.

### Tests
- `pytest phase2/tests tests` desde la raíz: **105 passed**.
- `ruff check phase2/src phase2/tests phase2/app src tests`: limpio.

### Propuesta nueva
12. El README dice que el 0,4941 del pose-MLP es "macro-F1 over 14 classes". En realidad es el promedio sobre 18 (0,6353 × 14/18). Es una frase publicada y no se tocó: corregirla si se quiere.
