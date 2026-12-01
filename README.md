<div align="center">

<img src="https://raw.githubusercontent.com/makore-0612/vibe-rhythming/refs/heads/main/assets/logoinst.png" width="260" alt="UNAM · IIMAS · Licenciatura en Ciencia de Datos"/><br/>

# Un estudio iterativo bajo CRISP-DM sobre *The Spanish Fake News Corpus*

### **FakeDeS at IberLEF 2021**

#### Ángel J. Zamora, Miguel A. García, Nadia Ramos

*Instituto de Investigaciones en Matemáticas Aplicadas y en Sistemas*<br/>
*Universidad Nacional Autónoma de México*

Noviembre, 2026

</div>

> **Notas de los autores.** El proyecto fue realizado con base en las notas del curso Minería de Datos, impartido para la Licenciatura en Ciencia de Datos por la Dra. Ileana Angélica Grave Aguilar.

---

## Resumen

Presentamos un sistema para la tarea FakeDeS de IberLEF 2021, que consiste en clasificar noticias en español como verdaderas o falsas a partir de su texto, desarrollado conforme a la metodología CRISP-DM. Entrenamos con la versión 1.0 de *The Spanish Fake News Corpus* (noticias de medios mexicanos de 2018) y evaluamos sobre la versión 2.0 (noticias iberoamericanas de 2020 y 2021), con la F1 de la clase *Fake* como métrica principal. El análisis exploratorio mostró que la fuente casi determina la clase (V de Cramér de 0.996 en entrenamiento), por lo que validamos con particiones agrupadas por fuente y borramos del texto los nombres de medio. En una primera iteración, el sistema elegido por protocolo, una regresión logística sobre n-gramas de palabras y caracteres, obtuvo 0.730 en validación cruzada y 0.676 en prueba (IC95 [0.629, 0.722]), por debajo del baseline oficial BoW + SVM (0.7217). En una segunda iteración, posterior a la primera evaluación, ajustar el umbral de decisión a 0.34 llevó la F1 a 0.735 y un *stacking* de la regresión logística con BETO, a 0.736. Ambos sistemas empatan entre sí y ninguno supera al baseline oficial fuera de su intervalo de confianza. El modelo distingue sobre todo registros de redacción (nota de prensa frente a texto informal) y su principal falla son las noticias falsas largas escritas como nota de prensa.

El reporte completo, con todas las tablas y figuras, se entrega aparte. Este documento resume el proyecto y describe cómo reproducirlo.

---

## 1. Introducción

La desinformación, entendida como la difusión intencionada de información falsa o engañosa para influir en la opinión pública o causar daño, se ha vuelto uno de los principales riesgos del ecosistema informativo digital. Frente a un volumen de contenido que rebasa la capacidad de verificación humana, resulta necesario contar con herramientas automáticas que apoyen la identificación de noticias falsas, particularmente en español y en el contexto latinoamericano.

Nos basamos en *FakeDeS: Fake News Detection in Spanish Shared Task at IberLEF 2021*, organizada en colaboración con MexLef. Seguimos la metodología CRISP-DM, que organiza el proyecto en seis fases: entendimiento del negocio, entendimiento de los datos, preparación, modelado, evaluación y despliegue. Como la metodología es cíclica, presentamos dos iteraciones de modelado y evaluación: la primera con los sistemas fijados antes de abrir el conjunto de prueba y la segunda con las mejoras que propusimos después de analizar sus errores.

El sistema no pretende determinar qué es verdad. Ninguno de los 21 equipos de FakeDeS 2021 verificó hechos contra fuentes externas, y nuestro planteamiento tampoco lo hace: lo concebimos como una herramienta de apoyo que permita a equipos de verificación priorizar qué contenido revisar primero, mientras que la decisión final sigue siendo humana.

---

## 2. Tarea y datos

### 2.1 Tarea y métrica

La tarea consiste en predecir si una noticia es verdadera (*True*) o falsa (*Fake*) a partir de su titular y su texto. Tomando *Fake* como clase positiva, la métrica oficial es:

$$F1_{fake} = \frac{2 \cdot P_{fake} \cdot R_{fake}}{P_{fake} + R_{fake}} = \frac{2\,TP}{2\,TP + FP + FN}$$

Como el conjunto de prueba contiene solo 572 noticias, la reportamos con un intervalo de confianza al 95% por *bootstrap*. Establecimos como criterio de éxito técnico superar el baseline oficial BoW + SVM (0.7217) con un modelo que use únicamente el titular y el texto; una diferencia que quede dentro del intervalo de confianza no la consideramos una mejora.

<p align="center"><em><b>Tabla 1.</b> Resultados oficiales de FakeDeS 2021 en el conjunto de prueba.</em></p>

| Referencia | F1 fake | F1 true | Exactitud |
|:--|:--:|:--:|:--:|
| Baseline: 3-gramas con SVM | 0.7063 | 0.6883 | 0.6976 |
| Baseline: BoW con SVM | 0.7217 | 0.7359 | 0.7290 |
| Baseline: BETO | 0.7321 | 0.7432 | 0.7378 |
| 2.° lugar: HAHA | 0.7548 | 0.7522 | 0.7535 |
| 1.er lugar: GDUFS_DM | 0.7666 | 0.7649 | 0.7657 |

Los dos primeros lugares no son directamente comparables con nuestro planteamiento: HAHA codificó la fuente y el tema como variables, y GDUFS_DM inicializó su memoria de muestras con ejemplos del conjunto de prueba.

### 2.2 Corpus

*The Spanish Fake News Corpus* se publica bajo licencia CC BY 4.0 y contiene 1,543 noticias en tres archivos. La versión 1.0 (`train.xlsx`, 676 noticias, y `development.xlsx`, 295) reúne noticias de medios mexicanos publicadas entre enero y julio de 2018. La versión 2.0 (`test.xlsx`, 572 noticias) reúne noticias de otros países iberoamericanos publicadas entre noviembre de 2020 y marzo de 2021, con COVID-19 como tema principal (41.4%). Ambas versiones están balanceadas entre clases y se armaron por pares de noticia falsa y verdadera sobre un mismo hecho.

<p align="center"><img src="figuras/8_1_fuentes_frecuentes.png" width="90%"/></p>

<p align="center"><em><b>Figura 1.</b> Las 15 fuentes más frecuentes por versión y su clase.</em></p>

El hallazgo que guió todo el proyecto es que la fuente casi determina la clase (Figura 1). En la versión 1.0, las falsas provienen sobre todo de sitios satíricos o de rumores, como *El Dizque* o *El Ruinaversal*, y las verdaderas de periódicos establecidos; en *train*, el 93.0% de las noticias proviene de un medio que publica una sola clase. En cambio, la asociación entre tema y clase es prácticamente nula.

<p align="center"><em><b>Tabla 2.</b> Asociación de la fuente y el tema con la clase (V de Cramér).</em></p>

| Partición | Fuente | Tema |
|:--|:--:|:--:|
| *train* | 0.996 | 0.099 |
| *development* | 1.000 | 0.079 |
| *test* | 0.956 | 0.015 |

Asimismo, las dos versiones difieren en formato. En la 1.0, los números y las URLs se reemplazaron por las marcas `*NUMBER*` y `*URL*`, y casi todos los textos empiezan repitiendo el titular; en la 2.0 no ocurre ninguna de las dos cosas. Por otro lado, encontramos 11 pares de casi duplicados, 9 de ellos entre particiones, y 72 titulares vacíos en el test, todos de noticias falsas. El 45.1% de las palabras distintas del test no aparece en la versión 1.0.

---

## 3. Metodología

```mermaid
flowchart LR
    A[train + development<br/>971 noticias] --> B[Eliminar casi duplicados<br/>961 noticias]
    B --> C[Normalizar formato<br/>titular repetido · NUMBER · URL · espacios]
    C --> D[Borrar nombres de medio<br/>léxico de 222 términos]
    D --> E[5 particiones agrupadas<br/>por fuente]
    E --> F[Modelado y selección<br/>con validación cruzada]
    F --> G[Evaluación única<br/>en test]
```

<p align="center"><em><b>Figura 2.</b> Flujo de preparación, validación y evaluación.</em></p>

### 3.1 Preparación

Eliminamos 10 noticias de la versión 1.0 que eran copias de noticias de otra partición, de modo que *train* y *development* quedaron en 961 noticias. Después normalizamos el formato de ambas versiones con reglas deterministas, que no aprenden de los datos y por lo tanto no introducen fuga al aplicarse al test: quitamos el titular repetido al inicio del texto, anonimizamos números y URLs en la versión 2.0 y normalizamos espacios.

Para eliminar el atajo de la fuente, excluimos de la entrada la fuente, el enlace y el tema, y construimos un léxico de 222 nombres y dominios de medio, únicamente con *train* y *development*, que borramos del texto. Las funciones de limpieza viven en [utils_fakedes.py](utils_fakedes.py), de modo que el modelado y la evaluación aplican exactamente la misma transformación.

### 3.2 Validación agrupada por fuente

Formamos 5 particiones con `StratifiedGroupKFold`, agrupadas por fuente normalizada, de modo que ningún medio aparece a la vez en entrenamiento y en validación. Esta decisión resultó indispensable: con particiones aleatorias, la F1 sube entre 0.09 y 0.11 solo por reconocer el estilo de medios ya vistos. Antes de comparar fijamos una regla de selección: entre las configuraciones cuya F1 media queda a menos de un error estándar de la mejor, elegir la más simple.

### 3.3 Modelos

En la primera iteración comparamos regresión logística (RL), SVM lineal y Naive Bayes complementario sobre TF-IDF de palabras, de caracteres y su unión, además de un Random Forest sobre 10 rasgos de estilo. En la segunda iteración probamos el ajuste del umbral de decisión, un *stacking* de bases clásicas (RL, XGBoost y Random Forest) y un *stacking* con BETO (`dccuchile/bert-base-spanish-wwm-uncased`), ajustado con truncado de cabeza y cola (128 + 382 *tokens*) en una GPU local de 4 GB.

---

## 4. Protocolo experimental

En la primera iteración, ningún cuaderno de modelado carga el conjunto de prueba; este se usa una sola vez, en [05-evaluacion.ipynb](05-evaluacion.ipynb). Como la segunda iteración parte de los errores observados en el test, sus resultados no son estimaciones independientes. Para acotar el sesgo seguimos cuatro reglas: cada configuración se elige solo con la validación cruzada agrupada, las reglas de decisión se fijan antes de ver los resultados de cada bloque, el test se carga una sola vez por bloque y los resultados se reportan como sistemas aparte, sin reemplazar al principal. Distinguimos además entre sistemas fijados, definidos antes de correr su bloque, y exploratorios, propuestos después de ver resultados en prueba.

Las comparaciones en prueba usan el *bootstrap* pareado (1,000 remuestreos) y la prueba de McNemar. Usamos la semilla 42 en todos los procesos aleatorios.

---

## 5. Resultados

### 5.1 Primera iteración

<p align="center"><img src="figuras/3_1_representacion_estructura.png" width="95%"/></p>

<p align="center"><em><b>Figura 3.</b> F1 de fake por representación, estructura de entrada y modelo en validación cruzada agrupada.</em></p>

Como se puede apreciar en la Figura 3, usar solo el texto es la mejor estructura en los tres modelos, mientras que el titular solo queda alrededor de 0.46. Con la regla de selección elegimos una regresión logística sobre uni y bigramas de palabras más n-gramas de caracteres de 2 a 5, con 18,252 atributos, a la que en adelante llamamos el principal.

<p align="center"><em><b>Tabla 3.</b> F1 de fake en validación cruzada agrupada y en prueba (primera iteración).</em></p>

| Sistema | CV | Test | IC95 test | Precisión | Exhaustividad |
|:--|:--:|:--:|:--:|:--:|:--:|
| **LR texto (principal)** | 0.730 | **0.676** | [0.629, 0.722] | 0.839 | 0.566 |
| SVM texto (mejor media en CV) | 0.733 | 0.675 | [0.625, 0.721] | 0.843 | 0.563 |
| Réplica BoW + SVM | 0.707 | 0.660 | [0.608, 0.707] | 0.771 | 0.577 |
| Réplica 3-gramas + SVM | 0.679 | 0.618 | [0.563, 0.665] | 0.707 | 0.549 |
| Random Forest (estilo) | 0.608 | 0.505 | [0.446, 0.560] | 0.661 | 0.409 |

El principal no cumple el criterio de éxito, pues el baseline oficial queda en el borde superior de su intervalo. Frente a nuestra réplica BoW gana +0.016 (IC95 pareado [−0.028, +0.060]), una diferencia no demostrada. Destacamos que tiene una precisión alta pero una exhaustividad baja: el 84% de las noticias que marca son falsas, pero deja pasar el 43% de ellas. En el cuartil de noticias más largas solo detecta el 24.2% de las falsas, contra el 78.2% en el más corto.

### 5.2 Segunda iteración

<p align="center"><img src="figuras/2_1_umbral_curva_cv.png" width="80%"/></p>

<p align="center"><em><b>Figura 4.</b> Métricas del principal según el umbral de decisión en validación cruzada agrupada.</em></p>

La baja exhaustividad sugería que el umbral de 0.5 era demasiado alto. El umbral que maximiza la F1 media en validación es 0.34 (Figura 4), que en prueba lleva la F1 a 0.735 (IC95 [0.696, 0.771]). No obstante, la mejora no se traduce en más aciertos: detecta 65 falsas más a cambio de marcar 74 verdaderas más como falsas (McNemar *p* = 0.498).

El *stacking* de bases clásicas no mejoró a la regresión logística sola (0.684 en validación anidada), porque las tres bases compartían el mismo sesgo de longitud. En cambio, BETO se equivoca en noticias distintas que la regresión logística, y su combinación por *stacking* (sistema 3) obtuvo 0.746 en validación y 0.736 en prueba. Por otro lado, BETO falla en la partición de la sátira: como la validación agrupa por fuente, nunca ve noticias de *El Ruinaversal* al entrenar en esa partición y las lee como verdaderas.

En las exploraciones posteriores, BERTIN fue la mejor base en validación (0.810), pero en prueba cayó a 0.726. Al medir qué tan bien completa *tokens* ocultos en distintos grupos de noticias, encontramos indicios de contaminación de estilo en su preentrenamiento, no de memorización de noticias concretas.

<p align="center"><img src="figuras/11_1_resumen_f1_test.png" width="90%"/></p>

<p align="center"><em><b>Figura 5.</b> F1 de fake en prueba de los principales sistemas del proyecto, con su intervalo de confianza, frente a los resultados oficiales.</em></p>

<p align="center"><em><b>Tabla 4.</b> Sistemas finales. Los resultados de la segunda iteración no son estimaciones independientes.</em></p>

| Sistema | Tipo | CV | Test | IC95 test |
|:--|:--|:--:|:--:|:--:|
| LR texto (principal) | Elegido por protocolo | 0.730 | 0.676 | [0.629, 0.722] |
| LR texto, umbral 0.34 | Sistema aparte | 0.744 (anidada) | 0.735 | [0.696, 0.771] |
| 3. *Stacking* LR + BETO | Sistema aparte | 0.746 | 0.736 | [0.690, 0.778] |
| E4. *Stacking* no negativo + umbral anidado | Exploratorio | 0.813 | 0.755 | [0.715, 0.794] |

En prueba, los finalistas no se distinguen entre sí ni del umbral de 0.34. Por ello, el sistema elegido por protocolo sigue siendo el principal, ya que es el único cuyo resultado en prueba es una estimación independiente; los mejores sistemas de la segunda iteración son el umbral de 0.34 y el sistema 3, que reportamos como empatados.

---

## 6. Interpretabilidad

Como el principal es lineal, sus coeficientes indican qué atributos empujan hacia cada clase. Hacia *Fake* empujan conectores y palabras de discurso argumentativo o conversacional (*ya*, *esto*, *todo*, *nos*, *pues*), y hacia *True*, marcas de redacción periodística: la marca de número anonimizado, verbos de atribución (*aseguró*, *destacó*) y fechas. Las explicaciones de LIME coinciden con esos coeficientes (Spearman de 0.834), y los tres finalistas de la segunda iteración deciden sobre todo por el mismo criterio.

Concluimos que el modelo distingue registros de redacción y no hechos, lo que explica el patrón de errores: una noticia falsa escrita como nota de prensa pasa como verdadera.

---

## 7. Limitaciones y trabajo futuro

Todo lo obtenido en la segunda iteración se decidió después de ver el conjunto de prueba, por lo que sus resultados en prueba no son estimaciones independientes. Además, los hiperparámetros de las bases se eligieron sin validación anidada y el *stacking* con BETO usó un esquema simplificado con fuga residual, lo que vuelve optimistas las estimaciones de validación. Con 572 noticias de prueba, tampoco es posible separar sistemas cuya F1 difiera alrededor de 0.02. Asimismo, nuestras réplicas de los baselines quedaron 0.06 por debajo de las oficiales, diferencia que atribuimos en parte a que no lematizan.

Como trabajo futuro identificamos tres líneas. La primera es incorporar más ejemplos de sátira al entrenamiento, pues es el género con el punto ciego más claro. La segunda es evaluar los *transformers* con corpus de preentrenamiento conocidos y particiones que aíslen mejor las fuentes, para determinar si su ventaja proviene del contenido de las noticias o de rasgos propios de cada medio. La tercera, conforme a la última fase de CRISP-DM, es construir una API de demostración que reciba el titular y el texto de una noticia y devuelva la clase predicha junto con su probabilidad, aclarando que se trata de un clasificador de estilo y no de un verificador de hechos.

---

## 8. Conclusiones

En un corpus pequeño, con fuertes atajos de fuente y un cambio de dominio entre entrenamiento y prueba, la decisión que más pesó fue validar con particiones agrupadas por fuente. Sin ella, la validación habría reportado alrededor de 0.84, muy lejos del 0.676 que obtuvo el principal en prueba. Las mejoras de la segunda iteración, el ajuste del umbral y el *stacking* con BETO, alcanzan al baseline oficial en estimación puntual, pero no lo superan de forma demostrada. Aun con sus limitaciones, el proyecto muestra que una validación cuidadosa y honesta pesa más que la complejidad del modelo.

---

## Referencias

- Gómez-Adorno, H., Posadas-Durán, J. P., Bel-Enguix, G. y Porto Capetillo, C. (2021). *Overview of FakeDeS at IberLEF 2021: Fake News Detection in Spanish Shared Task*. https://sites.google.com/view/fakedes/home
- Posadas-Durán, J. P. (2021). *The Spanish Fake News Corpus*. GitHub. https://github.com/jpposadas/FakeNewsCorpusSpanish
- Posadas-Durán, J. P., Gómez-Adorno, H., Sidorov, G. y Escobar, J. J. M. (2019). Detection of fake news in a new corpus for the Spanish language. *Journal of Intelligent & Fuzzy Systems*, 36(5), 4869–4876.
- Cañete, J., Chaperon, G., Fuentes, R., Ho, J., Kang, H. y Pérez, J. (2020). *Spanish Pre-Trained BERT Model and Evaluation Data*. PML4DC Workshop at ICLR 2020.
- Huang, X., Xiong, J. y Jiang, S. (2021). *GDUF_DM at FakeDeS 2021: Spanish Fake News Detection with BERT and Sample Memory*. CEUR-WS Vol. 2943, 621–629.
- De la Rosa, J. et al. (2022). BERTIN: Efficient Pre-Training of a Spanish Language Model using Perplexity Sampling. *Procesamiento del Lenguaje Natural*, 68, 13–23.
- Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241–259.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

---

## Apéndice A. Reproducibilidad

### Estructura del repositorio

```
.
├── 01-analisis_exploratorio.ipynb   # Entendimiento del negocio y de los datos
├── 02-preparacion_datos.ipynb       # Limpieza, léxico de medios, rasgos y particiones
├── 03-modelos_lineales.ipynb        # Baselines y modelos lineales (primera iteración)
├── 04-modelo_arboles.ipynb          # Random Forest sobre rasgos de estilo
├── 05-evaluacion.ipynb              # Evaluación única en test (primera iteración)
├── 06-umbral.ipynb                  # Ajuste del umbral de decisión
├── 07-ensamble_stacking.ipynb       # Stacking de bases clásicas
├── 08-beto_resultados.ipynb         # Resultados de BETO
├── 09-ensamble_beto.ipynb           # Stacking con BETO y exploraciones
├── 10-finalistas.ipynb              # Finalistas, SHAP y LIME
├── 11-resumen_proyecto.ipynb        # Resumen del proyecto
├── utils_fakedes.py                 # Funciones compartidas por los notebooks
├── beto_entrenar.py                 # Ajuste fino de transformers (GPU)
├── beto_embeddings.py               # Embeddings de BETO sin ajustar
├── contaminacion_busqueda.py        # Búsqueda de las fuentes en mC4
├── contaminacion_mlm.py             # Prueba de contaminación por tokens ocultos
├── finalistas_lime.py               # LIME de los finalistas (GPU)
├── data/                            # Corpus original (CC BY 4.0)
├── figuras/                         # Figuras generadas por los notebooks
├── resultados/                      # Métricas, predicciones y reproducibilidad.xlsx
├── notas/                           # Notas de trabajo por fase de CRISP-DM
├── docs/                            # Propuesta del proyecto
├── environment.yml
└── requirements_beto.txt
```

Los modelos entrenados (`modelos/`) y el corpus procesado (`data/processed/`) no se versionan, pues se regeneran al ejecutar los notebooks.

### Ejecución

```bash
conda env create -f environment.yml
conda activate fakedes
```

Los notebooks se ejecutan en orden (01 → 11). Los *transformers* requieren una GPU NVIDIA con CUDA y los paquetes de [requirements_beto.txt](requirements_beto.txt), que se instalan con `pip` dentro del mismo entorno:

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements_beto.txt
```

Antes de [08-beto_resultados.ipynb](08-beto_resultados.ipynb) se ejecutan los scripts de los *transformers*, y antes de [10-finalistas.ipynb](10-finalistas.ipynb), el de LIME:

```bash
python beto_entrenar.py                       # BETO: 15 entrenamientos fuera de partición + 3 para el test
python beto_entrenar.py --modelo bertin-project/bertin-roberta-base-spanish --prefijo bertin
python beto_entrenar.py --modelo FacebookAI/xlm-roberta-base --prefijo xlmr --congelar_embeddings
python beto_embeddings.py
python contaminacion_busqueda.py
python contaminacion_mlm.py
python finalistas_lime.py                     # después de 09-ensamble_beto.ipynb
```

La configuración, los hiperparámetros y los resultados por partición de cada sistema se resumen en `resultados/reproducibilidad.xlsx`.

---

## Cita

```bibtex
@misc{zamora_garcia_ramos_2026_fakedes,
  title  = {Un estudio iterativo bajo CRISP-DM sobre The Spanish Fake News Corpus},
  author = {Zamora, Ángel J. and García, Miguel A. and Ramos, Nadia},
  year   = {2026},
  note   = {FakeDeS at IberLEF 2021. Proyecto final de Minería de Datos,
            Licenciatura en Ciencia de Datos, IIMAS, UNAM}
}
```

## Licencia

Código bajo licencia [MIT](LICENSE). *The Spanish Fake News Corpus* conserva la licencia CC BY 4.0 de sus autores originales.
