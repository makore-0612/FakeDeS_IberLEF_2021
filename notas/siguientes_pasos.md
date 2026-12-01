# Pasos posteriores a la primera evaluación

Fecha: 22 de noviembre de 2026, actualizado el 27 de noviembre. Entrega: 3 de diciembre. Todo lo que se probó a partir de la primera evaluación se eligió en CV agrupada y se reporta en el test como **sistema aparte** (el test ya se había visto).

| # | Paso | Cómo se hizo | Resultado |
|---|---|---|---|
| 1 | Ajustar el umbral de decisión del principal para subir la exhaustividad (0.566) | Umbral que maximiza la F1 de fake media en CV agrupada, aplicado una vez en el test (`06-umbral.ipynb`, `notas/umbral.md`) | ✅ 26-nov. Umbral 0.34; test 0.735 (IC95 [0.696, 0.771]) |
| 2 | BETO con truncado cabeza + cola (como GDUFS_DM) | `beto_entrenar.py` con los mismos folds (`resultados/folds.csv`), 5 folds × 4 épocas × 3 semillas, en la GPU local de la computadora de Miguel (`08-beto_resultados.ipynb`, `notas/ensamble_beto.md`) | ✅ 26–27-nov. BETO solo: 0.656 en CV (falla en el fold de la sátira, *El Ruinaversal*) y 0.693 en el test. Exploratorio: BERTIN 0.810 en CV y 0.726 en el test (contaminación de estilo); XLM-RoBERTa 0.639 en CV |
| 3 | Ensamble texto + estilo (+ BETO) | *Stacking* con pesos elegidos en CV sobre predicciones fuera de fold (`07-ensamble_stacking.ipynb`, `09-ensamble_beto.ipynb`, `notas/ensamble_stacking.md`, `notas/ensamble_beto.md`) | ✅ 26–27-nov. Sin BETO: CV anidada 0.684, test 0.696, no mejora a la LR sola. Con BETO: stacking LR + BETO 0.746 en CV (esquema B) y 0.736 en el test; los 5 stackings con BETO superan al principal (+0.059 a +0.080, IC pareado sin el 0) y empatan con el umbral 0.34 |
| 4 | Exportar el entorno y la hoja `resultados/reproducibilidad.xlsx` | `conda env export --no-builds > environment.yml`; hojas de configuración, hiperparámetros, resultados por fold, resumen y faltantes | ✅ |
| 5 | PDF de estudio y reporte final | A partir de las notas y los notebooks | En curso |

## Trabajo futuro
Una API de demostración que reciba el titular y el texto de una noticia y devuelva la clase predicha con su probabilidad. Podría cargar el modelo serializado de `modelos/` y aplicar `uf.preparar_noticia` con el léxico de `data/processed/lexico_medios.csv`. La interfaz tendría que aclarar que es un clasificador de estilo, no un verificador de hechos.
