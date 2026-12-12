# Roll Replay v4: pasos 0 y 1 (resumen)

Fecha: 2026-12-11. Trabajo en `repo/phase2` (no es un checkout de git; las diferencias se comprobaron contra `.work-v4/baseline`). Sin GPU, sin Kaggle, sin push.

## Resultado

**Paso 1 aprobado.** El pose-MLP v2, entrenado en CPU sobre el split real (train 46 247 / val 30 131, test sin tocar), obtiene en val:

| Métrica (val, mejor época 48 de 60) | Valor |
|---|---|
| `macro_f1_present` (14 clases) | **0,7548** (corte ≥ 0,58 → aprobado; última época: 0,7525) |
| `macro_f1_all18` | 0,5871 |
| `sink_rate` | 0,054 |
| accuracy | 0,7772 |

- **Comparación:** el mejor modelo anterior es el híbrido v1, con 0,4457 en `macro_f1_present`. El sumidero cae del 42–64 % de los modelos de imagen al 5,4 %.
- **F1 por clase en val:**
  - por encima de 0,7: standing 0,940; 5050 0,899; open_guard2 0,894; open_guard1 0,883; closed_guard1 0,839; mount1 0,796; closed_guard2 0,753; takedown1 0,723; mount2 0,702;
  - por debajo: side_control1 0,663; half_guard2 0,662; side_control2 0,661; takedown2 0,579; half_guard1 0,574.
- **Cautelas, dicho con honestidad:**
  - Es una sola semilla.
  - Val tiene entre 1 y 6 episodios por clase, así que las cifras por clase son ruidosas.
  - La época se eligió en val, aunque eso apenas añade optimismo (0,7548 frente a 0,7525 de la última).
  - Test no se ha evaluado: se hará una sola vez, al final.
- **Pendiente:** volver a puntuar el pose-MLP v1 con la métrica corregida. El código ya está listo (`pose_baseline.py`), pero no se ejecutó por falta de memoria en la máquina (ver abajo).

## Paso 0: métrica (verificado)

- `macro_f1_metrics` (`macro_f1_present`, `macro_f1_all18`, `sink_rate`) se usa en `train.py`, `evaluate.py`, `ensemble.py` y, ahora también, en `pose_baseline.py`.
- `train.py` hace el early stopping sobre `macro_f1_present` y registra `val_sink_rate` en MLflow en cada época.
- **B10 (`--resume`) ya estaba arreglado en `train.py`:**
  - el optimizador se construye con 2 grupos si se reanuda tras descongelar;
  - `patience_left` se guarda y se restaura;
  - `best_epoch` se lee de `best.pt`.
- Se añadió `tests/test_train_resume.py`. Sus tests **fallan con el código anterior** (`ValueError: loaded state dict has a different number of parameter groups`) y pasan ahora.

## Paso 1: qué se implementó

- **Features (`data.py`, solo funciones nuevas):**
  - centro = media de los keypoints con c ≥ 0,3 de los dos atletas;
  - escala = mediana del torso, con un **suelo de 0,1 × la diagonal de la caja**. El suelo es nuevo y se midió:
    - torso/diagonal tiene mediana 0,29 y p1 0,11;
    - los 224 frames con coordenadas de hasta ~119 tenían el torso en escorzo (ratio < 0,063);
    - con el suelo, el máximo de |coord| pasa a 6,6 y el p99 a 4,4, y solo cambia ~0,8 % de los frames;
  - vector de 175 = 102 de pose + 51 relativas + 2 flags + 20 ángulos.
- **Augmentación:** intercambio de atletas con X1↔X2, flip COCO, afín de vista, jitter, dropout de keypoints y de atleta. Cada worker del DataLoader recibe su propia semilla de RNG; sin eso, los workers repetirían las mismas augmentaciones.
- **Modelo:** `PoseMLPv2` (175 → 512 → 512 → 256 → 18, LayerNorm, GELU, dropout 0,3), en `model.py`. `load_checkpoint` sabe reconstruirlo.
- **Entrenamiento:** `pose_v2.py` + `configs/train_pose_mlp_v2.yaml`:
  - CE ponderada (pesos simétricos por el intercambio), label smoothing 0,1, sin focal;
  - AdamW 1e-3, wd 1e-4, cosine, 60 épocas, batch 512;
  - patience 15 sobre `macro_f1_present`.
- **Artefactos:** `repo/phase2/runs/pose_mlp_v2/` (`best.pt`, `summary.json`, informe de clasificación y matriz de confusión). Experimento MLflow `bjj-position-pose-mlp-v2`.

## Tests y lint

- `pytest phase2/tests tests`, desde la raíz del repo como en CI: **105 passed** (36 originales + 58 nuevos de phase2 + 11 de Phase 1). Al cerrar estrictamente el paso 0+1 eran 62 passed.
- `ruff check phase2/src phase2/tests phase2/app src tests`: limpio.
- **Ojo:** ruff ordena los imports de los tests de forma distinta según el directorio desde el que se lanza. Los "4 errores I001" que se veían desde `phase2/` no existen desde la raíz, que es como lo ejecuta CI. Los tests originales quedan byte a byte iguales al baseline.

## Incidencias

- `/tmp` no estaba lleno (4 KB usados). Aun así, se usó `.work-v4/tmp` como se pidió.
- `AGENTS.md` no es escribible (EPERM), así que no se registraron allí las lecciones.
- El entrenamiento del paso 2 lo detuvo el sistema en la época 9 por falta de memoria de la máquina, ajena al trabajo. No se relanzó. Detalles en `claude-full-project.md`.

## Actualización (2026-12-12): pose-MLP v1 vuelto a puntuar y paso 2 completo

**Pose-MLP v1 con la métrica corregida** (`pose_baseline.py`, CPU, salida en `runs/pose_baseline_v4metric/`)
- Reproduce exactamente el run publicado: mejor época 20, accuracy 0,6651, macro-F1 legacy 0,4941.
- Con la métrica corregida, **`macro_f1_present` es 0,6353**, con `all18` 0,4941 y `sink_rate` 6,8 %.
- **El 0,4941 publicado no es "sobre 14 clases", como dice el README:** coincide con `all18` (0,6353 × 14/18). No se cambió la frase publicada; queda como propuesta.
- **Ganancia real del paso 1** sobre el pose-MLP v1, con la misma métrica: **+0,12** (0,7548 frente a 0,6353), dentro del rango esperado en el plan (+0,05–0,12).

**Paso 2 (TCN temporal)**
- Relanzado tras el arreglo de memoria. Completó las 30 épocas y la mejor fue la 20. RSS estable en 710–890 MB; pico de 1 306 MB solo al leer el JSON.

| Val, mejor época 20 | `macro_f1_present` | `all18` | `sink_rate` |
|---|---|---|---|
| Sin post-proceso (por frame) | **0,7708** | 0,5995 | 0,030 |
| Media móvil de 9 frames | 0,7775 | 0,6047 | 0,028 |
| Media móvil de 15 frames | 0,7879 | 0,6128 | 0,027 |
| HMM-Viterbi (transiciones de train) | **0,8028** | 0,6244 | 0,025 |

- **Frente al paso 1:**
  - **+0,016** sin post-proceso; el criterio del issue era +0,03, así que por sí solo no lo cumple;
  - **+0,048** con HMM.
- **Por clase:**
  - mejoran los takedowns (takedown1 +0,05, takedown2 +0,06), side_control1 (+0,06) y closed_guard2 (+0,09);
  - empeoran side_control2 (−0,09), 5050 (−0,03) y half_guard1 (−0,02).
- **Cautelas:**
  - el post-proceso se eligió comparando 3 variantes en val (una pequeña selección en val);
  - es una sola semilla;
  - test sigue sin evaluar.
