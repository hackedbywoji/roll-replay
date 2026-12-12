# Roll Replay Phase 2: revisión del clasificador de posiciones (v3) y plan v4

Fecha: 2026-12-11. Revisión de solo lectura: no se modificó ningún fichero existente, no se entrenó nada y no se lanzaron trabajos de GPU. Fuentes: código en `repo/phase2/src/phase2/`, configs en `repo/phase2/configs/`, tests (`36 passed`), informes de val/test extraídos de `phase2/snapshots/*.zip` (classification reports, matrices de confusión, `summary.json`, `*_metrics.json`) y análisis con Python de `phase2/annotations.json`. Los scripts de análisis están en el scratchpad de la sesión; todas las cifras de abajo salen de ellos o de los informes.

---

## 1. Veredicto

El techo de ~0,35 **no es un límite de capacidad del modelo**. Lo producen tres causas, y ninguna se arregla con más épocas, más regularización, focal loss ni un backbone más grande.

**(a) La métrica y la clase sumidero.** Los modelos de imagen e híbridos mandan entre el **42 % y el 64 % de las predicciones de validación a back1/back2/turtle1/turtle2**, cuatro clases que no existen en validación. Además, `f1_score(..., average="macro")` sin `labels=` promedia sobre 18 clases y no sobre 14: el macro-F1 del v1 híbrido (0,3466) es exactamente la suma de 14 F1 dividida entre 18. Sobre las 14 clases presentes sería 0,4457.

**(b) La pose llega al modelo en coordenadas de píxel absolutas.** No hay normalización por persona y la escala cambia mucho entre cámaras: la longitud del torso es de 87–133 px en train y de 48–63 px en test. Las poses que faltan se rellenan con 0 antes del z-score, y no hay ninguna augmentación invariante a la vista.

**(c) Hay muy pocos episodios independientes.** Varias clases tienen solo 2 episodios en train, y todos vistos desde una única cámara.

El objetivo de 0,70 de macro-F1 en validación **es alcanzable pero no está garantizado**, y solo si se define sobre las 14 clases presentes en validación. Con la métrica actual de 18 clases, cualquier predicción de turtle/back limita el máximo a 14/18 = 0,78, y en la práctica a mucho menos. El camino con más probabilidad de éxito tiene la pose como núcleo y la imagen como apoyo:
- pose normalizada con augmentación de vista y de intercambio de atletas,
- un modelo temporal sobre poses,
- recortes de imagen centrados en los atletas,
- fusión tardía.

Estimación honesta: un macro-F1 de 0,62–0,72 sobre 14 clases.

---

## 2. Bugs e inconsistencias encontrados

Ordenados por impacto en la métrica.

### B1 (crítico, métrica): el macro-F1 se promedia sobre la unión de etiquetas reales y predichas
- **Dónde:** `train.py` (`f1_score(labels, preds, average="macro", zero_division=0)` en el bucle de época), `pose_baseline.py`, `evaluate.py` (`evaluate_checkpoint` y `majority_vote_6frame`) y `ensemble.py`.
- **Qué pasa:** sklearn sin `labels=` promedia sobre todas las clases que aparecen en `y_true` o en `y_pred`. Validación no tiene turtle ni back, pero si el modelo predice alguna de ellas cuenta como F1 = 0 en el promedio.
- **Comprobación:** v1 híbrido: suma de los 14 F1 / 18 = 0,3466 (el valor publicado); / 14 = **0,4457**. Ensemble: 0,3447 → **0,4431**.
- **Consecuencias:**
  - El denominador cambia entre modelos y entre épocas, así que las comparaciones (pose-MLP frente a híbrido, época 2 frente a época 5) no son homogéneas.
  - El early stopping elige el checkpoint con esa métrica contaminada.
  - El 0,5010 del pose-MLP tampoco se sabe sobre cuántas clases está calculado: estará entre 0,494 y 0,635 sobre 14 clases, según cuántas clases ausentes prediga.
- **Nota:** `classification_report_text` sí pasa `labels=range(18)`, por eso el informe muestra back/turtle con soporte 0. El arreglo es solo de la métrica escalar.

### B2 (crítico, comportamiento del modelo): back1 y back2 funcionan como clase sumidero para vistas desconocidas
Calculado a partir de precision/recall/support de los informes de validación (predicciones en las 14 clases = Σ recall·support/precision):

| Modelo | % de predicciones de val que caen en turtle/back (ausentes en val) |
|---|---|
| EfficientNet-B0 v1 | 64 % |
| EfficientNet-B0 V2 | 60 % |
| ResNet18 | 55 % |
| Híbrido v1 | 48 % |
| Ensemble | 47 % |
| Híbrido v3 | 42 % |

- Las matrices de confusión lo confirman. En V2 y en el híbrido v1, la columna **back1** recibe:
  - ~80 % de side_control2,
  - ~50–60 % de side_control1, half_guard1 y mount2,
  - ~40–50 % de 5050 y closed guard.
- Los takedowns se van a back2 y turtle1/2.
- La "baja recall" de side control (0,04) **no es confusión con mount ni con half guard: es el sumidero**. Por eso la precisión por clase es alta (0,9–1,0) y la recall muy baja en casi todas las clases.
- turtle/back son el **34,4 % del train** (15 926 de 46 247 frames) y el 0 % de val. Los pesos inversos a la frecuencia no lo compensan porque el problema no es el prior: la CNN aprende rasgos de escena y cámara (stream 09 = turtle, stream 14 = back) y, ante una vista nueva, cae en la clase cuyo fondo o encuadre se parece más.
- En test ocurre lo mismo con otros sumideros: V2 predice mount2 con recall 0,83 y precisión 0,15, y turtle2 con recall 0,94 y precisión 0,46.

### B3 (alto): las features de pose están en píxeles absolutos y las cámaras tienen escalas muy distintas
- El docstring de `data.py` asume que basta con estandarizar con media y desviación de train, porque no se conoce el tamaño de imagen. No basta.
- Mediana de la longitud del torso (de los hombros a la cadera) por stream:
  - train: 00 = 92, 03 = 87, 06 = 88, 09 = 102, 11 = 133, 14 = 109
  - val: 01 = 69, 04 = 65, 07 = 79, 12 = 132
  - **test: 02 = 51, 05 = 48, 08 = 56, 10 = 54, 13 = 63, 15 = 55**
- Rangos de coordenadas: en train y val, x ≈ 384–1300 y y ≈ 216–860. En test, x ≈ 0–610 y y ≈ 0–280. Todos los streams de test parecen grabados a otra resolución o con otro zoom.
- **Consecuencia:** en test la rama de pose recibe vectores muy fuera de distribución (posición y escala). Esto explica que el híbrido gane a V2 en val (0,3466 frente a 0,2861) y pierda en test (0,3845 frente a 0,4034). No es overfitting a val: la pose está rota en test.
- `relative_pose_features` (v3) también está en píxeles, así que `dist` depende de la escala de la cámara.

### B4 (alto): la pose que falta se rellena con 0 antes del z-score y no hay indicador de ausencia
- `pose_features` rellena con 0 y después se aplica `(x - mean)/std`. Un 0 se convierte en z ≈ −2 (comprobado: la x de la nariz de pose1 ausente da z = −2,00 y la y da −1,88). El valor es "legal" pero extremo, y la red no puede distinguir "no hay pose" de "pose en la esquina".
- **El 36,5 % de los frames** tiene solo una pose, y la ausencia depende mucho de la clase:
  - half_guard1: falta pose1 en el 51 % de los frames,
  - half_guard2: falta pose2 en el 51 %,
  - mount2: falta pose1 en el 45 %,
  - turtle1: falta pose2 en el 47 %.
- La ausencia también depende de la cámara (por ejemplo, stream 07 pierde pose1 en el 28 % de los frames y stream 13 solo en el 5 %).
- El modelo aprende "falta pose X → clase Y", un atajo que no se transfiere entre vistas.

### B5 (medio): en el híbrido, la augmentación geométrica se aplica a la imagen pero no a la pose
- `build_transforms(train=True)` aplica `RandomHorizontalFlip`, `RandomResizedCrop(0.7–1.0)`, `RandomRotation(10)` y `RandAugment` (con shear y translate).
- `HybridDataset` pasa la pose sin transformar. En el 50 % de los ejemplos la imagen está volteada y la pose no, así que la red de fusión recibe pares contradictorios.

### B6 (medio): la pose no tiene ninguna augmentación
- `PoseDataset` y `HybridDataset` no aumentan la pose, y son exactamente las features que deben generalizar a una cámara nueva.
- Hay dos simetrías **exactas** sin usar (verificadas en los datos, ver §3.3):
  - flip horizontal con intercambio izquierda/derecha de keypoints (la etiqueta no cambia),
  - **intercambio de atletas** pose1↔pose2 con intercambio de etiqueta X1↔X2.

### B7 (medio): en la fusión del híbrido domina la imagen
- La entrada es `concat[1280 imagen, 128 pose]` → `Linear`. Con el backbone descongelado, la imagen se ajusta rápido a train (la train loss cae de 1,42 a 0,72) y la pose pasa a segundo plano.
- La rama de pose (una sola capa de 128) es más débil que el pose-MLP (102→256→128). En la época 1 (backbone congelado) el híbrido v1 da 0,300 y el pose-MLP 0,387.
- Resultado: el híbrido rinde por debajo de su propia rama de pose (val accuracy de 0,42 frente a 0,665 del pose-MLP).

### B8 (medio): la selección del modelo es muy ruidosa
- Episodios independientes (rachas contiguas de la misma etiqueta) por clase:

| Clase | train | val | test |
|---|---|---|---|
| 5050_guard | 2 | 2 | 2 |
| closed_guard1 | 2 | 2 | 2 |
| half_guard1 / half_guard2 | 2 / 2 | 3 / 3 | 2 / 1 |
| mount1 | 3 | 1 | 2 |
| side_control1 | 2 | 1 | 1 |
| side_control2 | 5 | 6 | 4 |
| open_guard1/2 | 6 | 6 | 6 |
| takedown1/2 | 14 / 20 | 14 / 20 | 14 / 20 |
| standing | 38 | 38 | 38 |

- Además, **las tres vistas están sincronizadas**: el mismo número de frame tiene la misma etiqueta en el 100 % de los casos en las sesiones 1, 2, 4 y 6, y en el 98–99 % en la sesión 3. Val y test son *los mismos instantes* que train, vistos desde otra cámara.
- Con 1–3 episodios por clase, el F1 por clase en val salta de época a época (v3: 0,30 → 0,33 → 0,30 → 0,32 → 0,35 → 0,31…). Un "mejor checkpoint en la época 2" es en parte ruido.

### B9 (medio, techo de datos): los takedowns tienen ruido de etiqueta entre vistas
- En la sesión 5 (streams 11/12/13), la etiqueta coincide entre vistas sincronizadas solo en el **84–85 %** de los frames comunes; en las demás sesiones coincide en el 98–100 %.
- Los límites standing ↔ takedown1/2 se anotaron de forma distinta según la cámara. Esto limita el F1 de takedown (difícil superar ~0,5) y explica por qué el focal loss (que persigue los ejemplos "difíciles", muchos de ellos ruido de etiqueta) destrozó los takedowns.

### B10 (bajo, robustez): `--resume` está roto en varios casos
1. Si se reanuda después del descongelado con `freeze_epochs > 0`, se construye un optimizador de 1 grupo (`unfrozen=False`) y después se hace `optimizer.load_state_dict` de un estado de 2 grupos → `ValueError`.
2. `patience_left` no se inicializa en la rama de resume: si la primera época reanudada no mejora → `UnboundLocalError`.
3. `best_epoch = ckpt["epoch"]` sale de `last.pt`, no del mejor, así que `summary["val_accuracy"]` puede indexar mal `history`.

No afecta a los resultados publicados, pero sí afectará a la primera sesión de Kaggle que se corte.

### B11 (bajo): durante la fase congelada, las BatchNorm del backbone siguen actualizando estadísticas
- `_freeze` solo pone `requires_grad=False`, pero `model.train()` mantiene las BN en modo entrenamiento. Las estadísticas se adaptan a las 6 cámaras de train (más sesgo de vista).
- Para fine-tuning con pocos datos conviene congelar las BN (`m.eval()` en cada época).

### B12 (bajo): la augmentación de color puede borrar la identidad de los atletas
- Las clases X1/X2 dependen de *qué atleta* domina. En imagen, la única pista de identidad es la apariencia (el color del gi, etc.).
- `ColorJitter(saturation=0.2)` + `RandAugment(magnitude=9)` (Solarize, Posterize, Color, Equalize) pueden hacer indistinguibles a los dos atletas. Es un riesgo, no un bug verificado (las imágenes no están en local).

### Lo que está bien
- El split por stream es correcto y no hay fuga entre frames.
- El scaler se ajusta solo con train.
- `evaluate.py` recalcula el mismo scaler.
- `ensemble.py` usa bien las 102 primeras columnas del scaler de 153 dimensiones (es columna a columna).
- El voto de 6 frames no cruza streams.
- Los pesos de clase no se combinan con un sampler.
- Los tests pasan (36/36).

---

## 3. Diagnóstico: por qué se estanca en ~0,35 mientras el pose-MLP llega a 0,50

### 3.1 Causa 1: atajo de escena o vista más clase sumidero, amplificado por la métrica
- Cada sesión contiene un subconjunto distinto de clases, y train solo tiene **una** cámara por sesión. Para una CNN, lo más fácil es reconocer *la escena* (fondo, encuadre, iluminación, ropa), es decir, la sesión, y después elegir dentro de sus 2–5 clases. Eso da una train loss muy baja.
- Con la vista nueva de val, ese atajo falla y la salida cae en back1/back2/turtle: la mitad de las predicciones de val se pierden ahí (B2).
- La métrica de 18 clases añade además 4 ceros al promedio (B1).
- Por eso:
  - descongelar el backbone *empeora* val (aprende más escena),
  - más dropout o weight decay no lo arregla (no es varianza, es un atajo),
  - el ensemble no ayuda (los tres miembros tienen el mismo sumidero: el ensemble sigue con un 47 %).
- El pose-MLP no ve la escena, solo esqueletos, y por eso generaliza mejor (val acc 0,665, sin overfitting: val sube hasta la época 20).

### 3.2 Causa 2: la pose, que es la señal buena, entra mal en el modelo
- Hay coordenadas absolutas en píxeles con escalas muy diferentes entre cámaras (B3), ceros convertidos en z ≈ −2 sin indicador (B4), ninguna augmentación de vista (B6), augmentación de imagen y pose contradictorias (B5), y una fusión dominada por 1280 features de imagen (B7).
- El híbrido aprovecha solo una parte de la señal de pose y, en test, la recibe corrupta.
- El propio paper llega al 78,7 % de accuracy single-view **solo con poses**: el techo de la pose bien tratada está muy por encima de lo que se está usando.

### 3.3 Causa 3: pocos episodios, una sola vista por clase y ruido de etiqueta en los takedowns
- Hay 2–6 episodios por clase en train, todos desde una cámara. 46 k frames parecen muchos, pero son casi duplicados de unas ~150 secuencias. Fine-tunear 4 M de parámetros sobre eso es memorizar (B8).
- La validación tiene 1–6 episodios por clase, así que la elección de checkpoint es ruidosa.
- En los takedowns, el ~15 % de las etiquetas difiere entre cámaras (B9).
- **Dato útil que sale de aquí:** la semántica X1/X2 es perfectamente simétrica en los datos. La diferencia mediana de la y de la cadera (pose1 − pose2) cambia de signo entre X1 y X2:

| Clase | X1 | X2 |
|---|---|---|
| mount | −49 | +46 |
| open_guard | +131 | −126 |
| closed_guard | +56 | −45 |
| half_guard | +58 | −52 |
| side_control | −47 | +53 |
| turtle | −15 | +34 |

  Por tanto, **intercambiar pose1↔pose2 e intercambiar X1↔X2 es una augmentación exacta** que duplica los episodios de cada clase asimétrica (los "2 episodios" de half_guard1 pasan a ser 4, al sumar los de half_guard2). Es la palanca de datos más barata disponible.

Resumen: la imagen aprende la escena (causa 1), la pose no se aprovecha (causa 2) y no hay datos para compensar ninguna de las dos (causa 3).

---

## 4. Plan v4, ordenado y concreto

Regla general: cada paso tiene una métrica de corte. No se pasa al siguiente sin medirlo. Primero lo barato y en CPU; la GPU solo para la imagen.

### Paso 0: arreglar la métrica y volver a medir lo que ya existe (sin GPU de entrenamiento; solo inferencia)
**Cambios de código:**
- Nueva función en `evaluate.py`, usada por `train.py`, `pose_baseline.py`, `evaluate.py` y `ensemble.py`:
  ```python
  def macro_f1_metrics(labels, preds):
      present = sorted(set(labels))
      return {
          "macro_f1_present": f1_score(labels, preds, labels=present, average="macro", zero_division=0),
          "macro_f1_all18": f1_score(labels, preds, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0),
          "sink_rate": float(np.mean([p not in set(present) for p in preds])),
      }
  ```
- Early stopping sobre `macro_f1_present`. Registrar `sink_rate` en MLflow en cada época.
- **No** enmascarar en la inferencia los logits de las clases ausentes para la cifra oficial. Eso usa información de las etiquetas de val y sería trampa. Como diagnóstico aparte se puede informar de "F1 con máscara", para saber cuánto se ganaría eliminando el sumidero.

**Acción:** volver a evaluar en val los `best.pt` existentes (V2, v1, v3, ensemble) y, en CPU, el pose-MLP. Decidir con el usuario que **el objetivo de 0,70 es `macro_f1_present` en val (14 clases)**.

**Resultado esperado:** sin entrenar nada, el v1 híbrido pasa a 0,446 y el ensemble a 0,443. El pose-MLP se sitúa entre 0,49 y 0,63.

### Paso 1: pose v2, normalizada, con indicadores de ausencia y augmentación de vista (CPU, minutos)
Es el paso con más retorno esperado. Cambios en `data.py`, como funciones nuevas para no romper v1–v3:

1. **`normalized_pose_features(entry)`:**
   - Centro = media de los keypoints con `c ≥ 0.3` de ambos atletas.
   - Escala = mediana de la longitud del torso de los atletas presentes (de los hombros a la cadera); si falla, la diagonal de la caja conjunta.
   - `x' = (x − cx)/escala`, `y' = (y − cy)/escala`.
   - Los keypoints con `c < 0.3` pasan a `(0, 0, 0)`.
   - La pose que falta pasa a ceros **después** de normalizar, y se añaden 2 flags `has_pose1` y `has_pose2`.
   - Features relativas (dx, dy, dist) calculadas **en unidades normalizadas**.
   - Opcional: 8–10 ángulos articulares por atleta (codos, rodillas, caderas, inclinación del tronco). Son invariantes a escala y traslación.
   - Ya no hace falta un z-score global, o se aplica después de normalizar.
2. **`augment_pose(p1, p2, label)`**, solo en train:
   - **Intercambio de atletas** (p = 0,5): `p1, p2 = p2, p1`; etiqueta X1↔X2 (`5050_guard` y `standing` no cambian). Mapa: `{back1:back2, closed_guard1:closed_guard2, half_guard1:half_guard2, mount1:mount2, open_guard1:open_guard2, side_control1:side_control2, takedown1:takedown2, turtle1:turtle2}` y su inverso.
   - **Flip horizontal** (p = 0,5): `x → −x` e intercambio izquierda/derecha con el índice COCO `[0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15]`. La etiqueta no cambia.
   - **Afín de vista:** rotación de ±25°, escala isotrópica de 0,8–1,2 y **escala anisotrópica en x de 0,6–1,4** (simula el escorzo de una cámara con otro azimut), con shear de ±0,2.
   - **Ruido y robustez:** jitter gaussiano σ = 0,03 (en unidades de torso), dropout de keypoints del 10 % y, con p = 0,15, eliminar un atleta entero (activa su flag; simula un fallo del detector).
3. **Modelo `PoseMLPv2`:** entrada aproximada de 102+51+2+ángulos → 512 → 512 → 256 → 18, con LayerNorm, GELU y dropout 0,3. CE ponderada con label smoothing 0,1 (**sin focal**), AdamW 1e-3, wd 1e-4, cosine, 60 épocas, batch 512.

**Corte:** `macro_f1_present` en val ≥ 0,58. Si no se alcanza, revisar la normalización con una visualización de esqueletos por stream antes de seguir.

**Esperado:** +0,05–0,12 sobre el pose-MLP con la métrica corregida. La normalización arregla además el test (B3) sin tocar nada más.

### Paso 2: modelo temporal sobre poses (CPU o GPU barata, menos de 1 h)
- Ventanas de T = 16 frames consecutivos del mismo stream (ordenados por `frame`; cortar si el hueco es mayor de 5 frames), con las features del paso 1 y la misma augmentación aplicada de forma coherente a toda la ventana.
- Modelo: TCN 1D (3 bloques, kernel 3, 128 canales, dilataciones 1/2/4) o un GRU bidireccional de 128. Predice la etiqueta del frame central.
- Postproceso opcional: suavizado con una mediana de 9–15 frames o un HMM con una matriz de transición estimada en train.
- **Por qué:** los takedowns y las transiciones son movimiento. Y el voto de 6 frames apenas da +0,3 pp porque sus errores son sistemáticos de la vista, no aleatorios: un modelo temporal aprende dinámica, no solo vota.

**Esperado:** +0,03–0,07, sobre todo en takedowns y en half guard ↔ side control.

### Paso 3: rama de imagen sobre recortes de los atletas (GPU, Kaggle)
- **Cambio principal:** nueva `CropDataset`. Recorte cuadrado = unión de las cajas de los keypoints con `c ≥ 0.3` de ambos atletas, más un 20 % de margen, redimensionado a 224. Si no hay pose, se usa el frame completo. Esto quita la mayor parte de la escena y ataca directamente el sumidero (B2) y la diferencia de escala de test.
- **Augmentación:**
  - quitar `RandAugment`,
  - `ColorJitter(0.2, 0.2, 0.0)` (saturación 0: preserva el color del gi y, con él, la identidad X1/X2),
  - `RandomResizedCrop(scale=(0.85, 1))`, flip y rotación de 10°.
- **Entrenamiento:**
  - congelar las BN (B11),
  - `lr_backbone 1e-4`, máximo 6–8 épocas, patience 3 sobre `macro_f1_present`,
  - CE ponderada con label smoothing 0,1.
  - Mantener EfficientNet-B0.
- **Métrica de control:** `sink_rate` en val **< 10 %**. Si sigue por encima del 30 %, el atajo de escena persiste y la imagen no debe entrar en la fusión.

**Esperado (solo imagen):** 0,45–0,55 en `macro_f1_present`. Su valor real está en la fusión.

### Paso 4: fusión tardía de pose temporal e imagen recortada
- Sin entrenamiento conjunto: `log p = w·log p_pose + (1−w)·log p_img`, con un único `w` ajustado en val (un solo parámetro, riesgo de sobreajuste bajo). Se reutiliza la infraestructura de `ensemble.py`; hay que añadir el miembro de pose.
- Alternativa, si se quiere un modelo único: reentrenar el híbrido con la rama de pose del paso 1 (MLP v2 preentrenado, inicialmente congelado), la imagen recortada y **modality dropout** (anular las features de imagen con p = 0,5 durante el entrenamiento) para que la pose no quede en segundo plano (B7). Si se usa flip, aplicar la misma decisión de flip a la imagen y a la pose (B5).

**Esperado:** +0,02–0,05 sobre el mejor componente.

### Paso 5: cierre
- Arreglar `--resume` (B10) **antes** de cualquier entrenamiento largo en Kaggle.
- Fijar los hiperparámetros en val y evaluar test **una sola vez**, con `macro_f1_present` (en test, con 18 clases presentes, coincide con `all18`) y con `sink_rate`.
- Para el modelo de producción (no para medir): reentrenar con train + val con la receta congelada. Duplica las vistas por clase, y es probablemente la mejora real más grande para el producto.

### Escalera esperada (val, `macro_f1_present`)

| Paso | Estimación | Acumulado |
|---|---|---|
| 0. Métrica corregida (mejor modelo actual) | 0,45 | 0,45 |
| 1. Pose v2 normalizada + intercambio/flip/afín | +0,08–0,18 sobre la base | 0,58–0,66 |
| 2. Temporal sobre pose | +0,03–0,07 | 0,62–0,70 |
| 3 + 4. Imagen recortada + fusión | +0,02–0,05 | **0,64–0,74** |

0,70 queda dentro del rango, pero en la mitad alta. Los takedowns (ruido de etiqueta, B9) y side_control1 (1 episodio en val) son los que más pueden impedirlo.

---

## 5. Qué no hacer

- **No usar un backbone más grande** (B2/B3, ConvNeXt, ViT). El cuello de botella es el atajo de escena con una sola vista por clase. Más capacidad memoriza la escena más rápido: lo muestra la caída de val al descongelar.
- **No añadir más augmentación genérica de imagen** (RandAugment más fuerte, mixup, cutmix sobre el frame completo). No cambia la vista ni quita el fondo, y puede borrar la identidad X1/X2. La augmentación que importa es la geométrica *de pose* (paso 1) y el recorte (paso 3).
- **No volver al focal loss.** Arregló 5050 pero hundió takedown1/2 (0,30 → 0,08 y 0,14 → 0,03) y mount2, porque persigue los ejemplos "difíciles", que en takedowns son en gran parte ruido de etiqueta (B9). Es mejor CE ponderada con label smoothing.
- **No seguir ajustando el híbrido v3** (dropout, wd, lr, épocas de congelado). Ataca la varianza, y el problema es el sesgo de escena y la representación de la pose. v1 y v3 empatan (0,3466 frente a 0,3460) por algo.
- **No hacer ensembles de los modelos actuales.** Comparten el sumidero (el ensemble sigue con un 47 %) y no aporta nada (0,3447 frente a 0,3466). Solo tiene sentido un ensemble de pose e imagen recortada (paso 4).
- **No usar multi-vista.** Las vistas están sincronizadas por número de frame: usar en val la vista de train del mismo instante es fuga (esos frames y sus etiquetas están en train). Además, el producto Roll Replay es de una sola cámara.
- **No enmascarar turtle/back en la inferencia de val** para dar la cifra oficial. Es usar la composición de etiquetas de val, y en test o en producción esas clases existen.
- **No elegir checkpoints ni pesos de fusión mirando test**, ni repetir la evaluación de test en cada iteración. Ya hay señales de que val y test no concuerdan (B3); arreglar la normalización es la solución, no seleccionar con test.
- **No esperar mucho del voto de 6 frames.** Da +0,003 porque los errores son sistemáticos de la vista. Lo temporal útil es un modelo que aprenda dinámica (paso 2).
- **No combinar un sampler ponderado con pesos de clase** (ya lo advierten las configs), ni subir el peso de las clases turtle/back: son el sumidero.

---

## Anexo: comprobaciones realizadas
- Tests: `PYTHONPATH=src ../.venv/bin/python -m pytest -q tests` → 36 passed.
- Recalculado el macro-F1 del v1 híbrido y del ensemble a partir de sus informes: 18 frente a 14 clases (B1).
- Porcentaje de predicciones de val en clases ausentes, a partir de precision/recall/support (B2). Matrices de confusión de V2 y del híbrido v1 revisadas visualmente: el sumidero principal es la columna back1.
- Desde `annotations.json`:
  - rangos de coordenadas y longitud del torso por stream (B3),
  - ausencia de poses por clase y por stream (B4),
  - episodios por clase y split (B8),
  - coincidencia de etiquetas entre vistas sincronizadas (B8/B9),
  - signo de la y de cadera y de hombros pose1 − pose2 por clase, que valida la simetría X1/X2 en la que se apoya la augmentación de intercambio (§3.3).
- No verificado (las imágenes no están en local): la resolución real de las imágenes por stream y el riesgo de color/identidad (B12). Conviene comprobarlo en Kaggle con `PIL.Image.open(...).size` para unas pocas imágenes de cada stream.
