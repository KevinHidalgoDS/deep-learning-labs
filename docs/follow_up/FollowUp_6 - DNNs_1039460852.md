---
title: "FollowUp 6"
author: "_Kevin Ferney Hidalgo Higuita_"
date: "05 de Diciembre de 2026"
institute: "Universidad Nacional de Colombia, Sede Medellín"
description: ""

# --- Configuraciones para Pandoc (PDF) ---
lang: es-CO
bibliography: docs/referencias.bib
csl: docs/ieee.csl

# Formato visual del PDF (LaTeX)
geometry:
  - top=2.5cm
  - bottom=2.5cm
  - left=3cm
  - right=2.5cm
fontsize: 12pt
linestretch: 1.15
papersize: letter
toc: true
toc-depth: 2
---

<hr style="border:2px solid #CC00FF;">

<div style="display:flex; justify-content:center; align-items:center; gap:25px; flex-wrap:nowrap; margin:5px 0;">
    <a href="https://medellin.unal.edu.co" target="_blank">
        <img src="https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcR9ItLTT_F-3Q30cu7ZCCoKmuFGBt22pe7pNA"
             style="height:60px; width:auto; max-width:150px; object-fit:contain;" alt="Logo UNAL">
    </a>
    <a href="https://minaslap.net/?redirect=0" target="_blank">
        <img src="https://minaslap.net/pluginfile.php/1/core_admin/logo/0x200/1770226238/Logo%20MinasLAP-3%20%281%29.png"
             style="height:60px; width:auto; max-width:180px; object-fit:contain;" alt="Logo MinasLAP">
    </a>
    <a href="https://micampus.unal.edu.co" target="_blank">
        <img src="https://micampus.unal.edu.co/pluginfile.php/1/theme_almondb/sliderimage1/1788871931/Slider_1.png"
             style="height:60px; width:auto; max-width:200px; object-fit:contain;" alt="Logo MiCampus">
    </a>
</div>

<h2 align="center" style="font-size:1.4em; margin:6px 0;">Deep Learning 2026-2S</h2>
<h3 align="center" style="font-size:1.05em; margin:4px 0;">Follow Up 6 </h3>
<h4 align="center" style="font-size:0.9em; margin:4px 0; color:#555;">Semana 6</h4>

<p align="center" style="font-size:0.82em; line-height:1.3; margin:6px 0;">
Departamento de Ciencias de la Computación y de la Decisión<br>
Facultad de Minas · Universidad Nacional de Colombia<br>
Docente: John R. Ballesteros
</p>

<hr style="border:1px solid #CC00FF; margin:8px 0;">

<p style="font-size:0.78em; line-height:1.35; margin:4px 0;"><b>Equipo de trabajo:</b></p>

<table style="width:100%; font-size:0.72em; line-height:1.25; border-collapse:collapse;">
  <tr>
    <td style="padding:2px 6px;">• Kevin F. Hidalgo Higuita</td>
    <td style="padding:2px 6px;">📧 <i>kfhidalgoh@unal.edu.co</i></td>
  </tr>
</table>

<p align="center" style="font-size:0.75em; margin:8px 0 0 0;">
📅 05 de Diciembre de 2026 ·
<a href="https://github.com/KevinHidalgoDS/deep-learning-labs">
  <img src="https://img.shields.io/badge/repository-GitHub-181717.svg" alt="GitHub Repo" style="vertical-align:middle;">
</a>
</p>

<p align="center" style="font-size:0.68em; color:#777; margin:4px 0 0 0;">
<i>Nota: el tema del navegador puede afectar la visualización de la presentación.</i>
</p>

---

# Punto 1

In the notebook: SemanticSimilaritySearch.ipynb Use the universal sentence encoder from Google Hub, to embed and compare movies. Please make at least 5 examples of movies and comment on your results, you can use the same field “original_name” or these two suggestions: the “tagline” or the “title” fields of the movies_metadada.csv.

<!-- En el notebook `SemanticSimilaritySearch.ipynb`, utiliza el *Universal Sentence Encoder* de Google Hub para generar *embeddings* y comparar películas. Incluye al menos 5 ejemplos de películas y comenta los resultados obtenidos; puedes utilizar el campo `original_name` o bien optar por los campos `tagline` o `title` presentes en el archivo `movies_metadata.csv`. -->

> revisar notebook

# Punto 2

Use the notebook companion Embedding_as_a_Service.ipynb to embed using the Hugging Face hosting embedding service, find the 3 closest answers to this question: “I lost my card, how can I get a replacement Medicare card”.

<!-- Utilice el complemento del cuaderno Embedding_as_a_Service.ipynb para incrustar usando el servicio de incrustación de alojamiento de Hugging Face, encuentre las 3 respuestas más cercanas a esta pregunta: "Perdí mi tarjeta, ¿cómo puedo obtener una tarjeta de Medicare de reemplazo?". -->

> revisar notebook

# Punto 3

Run the notebook FineTunning an LLM.ipynb to Fine Tune an LLM in order to make a translator from english to spanish using the eng.csv dataset. Try different sizes (multiples of ten thousand for example) of the dataset, what can you observe in the experiments? Does it improve when using more data?, use these two tasks “summarize”, “translate” for the LLMs.

<!-- Ejecute el cuaderno FineTunning an LLM.ipynb para afinar un LLM y crear un traductor del inglés al español utilizando el conjunto de datos eng.csv. Pruebe diferentes tamaños (múltiplos de diez mil, por ejemplo) del conjunto de datos, ¿qué puede observar en los experimentos? ¿Mejora al usar más datos? Utilice estas dos tareas “resumir”, “traducir” para los LLM. -->

> revisar notebook

# Punto 4

Run the notebook companion Text_Transformer_Encoder.ipynb and the provided image. Now use different image examples from the Internet, and different words in English and compare the results. What happens if you used the same words but in Spanish, why? 

<!-- Ejecuta el notebook complementario `Text_Transformer_Encoder.ipynb` junto con la imagen proporcionada. A continuación, utiliza diferentes ejemplos de imágenes de Internet, así como distintas palabras en inglés, y compara los resultados. ¿Qué sucede si utilizas las mismas palabras pero en español? ¿Por qué? -->

> revisar notebook

# Punto 5

Run and follow the instruction in the companion notebook: Image_Classification_CLIP.ipynb, write your findings. For the data use the imagery in the Faces.zip file, for that purpose uncompress the folder in your GDrive in the image_folder = "/content/drive/My Drive/Universidad/classification/images/"

<!-- Ejecuta y sigue las instrucciones del cuaderno complementario: `Image_Classification_CLIP.ipynb`, y anota tus hallazgos. Para los datos, utiliza las imágenes contenidas en el archivo `Faces.zip`; para ello, descomprime la carpeta en tu Google Drive en la siguiente ubicación: `image_folder = "/content/drive/My Drive/Universidad/classification/images/"`. -->

- Pick the best pre-train model: In the line: model, preprocess = clip.load("ViT-B/32")  # change the model by these: RN50, ViT-B/16, ViT-L/14, and compare the results.
- Pick the best Prompt: In the line: preprocessed_text = clip.tokenize(['a person without glasses', 'a person wearing glasses']) # make your own prompt, for example, using the prompts ‘photo of a man with no glasses’ and ‘photo of a man with glasses’ compare the results.
- Pick the best probability threshold: In the line:  if y_pred_proba > 0.6:  #change this probability value above and below and pick the best one for every prompt.
- Use the 100 images available in the faces dataset to create a Confusion Matrix: Use the 100 images available in the faces dataset to calculate the main metrics for the model, Accuracy (%): Acc = correct classified/total images.

<!-- - Elige el mejor modelo preentrenado: En la línea `model, preprocess = clip.load("ViT-B/32")`, prueba con otros modelos (como `RN50`, `ViT-B/16` o `ViT-L/14`) y compara los resultados.
- Elige el mejor *prompt* (instrucción): En la línea `preprocessed_text = clip.tokenize(['a person without glasses', 'a person wearing glasses'])`, define tus propios *prompts* —por ejemplo, «photo of a man with no glasses» y «photo of a man with glasses»— y compara los resultados.
- Elige el mejor umbral de probabilidad: En la línea `if y_pred_proba > 0.6:`, ajusta este valor (aumentándolo o disminuyéndolo) para determinar cuál ofrece el mejor rendimiento para cada *prompt*.
- Utiliza las 100 imágenes disponibles en el conjunto de datos de rostros (*faces dataset*) para crear una matriz de confusión y calcular las métricas principales del modelo, incluyendo la exactitud (*Accuracy*): `Acc = (número de clasificaciones correctas) / (total de imágenes)`. -->

---

<!-- comentario -->

[pto_2_lstm_iter_1_p]: D:\deep-learning-labs\reports\figures\lstm_20261123_144006_371814_5b89b542_predictions.png
[pto_2_lstm_iter_2_p]: D:\deep-learning-labs\reports\figures\lstm_20261124_162339_727340_5932939d_predictions.png
[pto_2_lstm_iter_1_l]: D:\deep-learning-labs\reports\figures\lstm_20261123_144006_371814_5b89b542_loss.png
[pto_2_lstm_iter_2_l]: D:\deep-learning-labs\reports\figures\lstm_20261124_162339_727340_5932939d_loss.png
[pto_3_lstm_p]: D:\deep-learning-labs\reports\figures\lstm_20261124_170636_822840_bc64bbf4_predictions.png
[pto_3_lstm_l]: D:\deep-learning-labs\reports\figures\lstm_20261124_170636_822840_bc64bbf4_loss.png
[pto_3_2_lstm_p]: D:\deep-learning-labs\reports\figures\lstm_20261124_173018_077529_72b788cb_predictions.png
[pto_3_2_lstm_l]: D:\deep-learning-labs\reports\figures\lstm_20261124_173018_077529_72b788cb_loss.png
[pto_4_lstm]: D:\deep-learning-labs\reports\figures\comparacion_lstm_351658fc82a8464a882177b9cebb672f.png


<!-- [pto_2_lstm_iter_1_p]: reports/figures/lstm_20261123_144006_371814_5b89b542_predictions.png
[pto_2_lstm_iter_2_p]: reports/figures/lstm_20261124_162339_727340_5932939d_predictions.png
[pto_2_lstm_iter_1_l]: reports/figures/lstm_20261123_144006_371814_5b89b542_loss.png
[pto_2_lstm_iter_2_l]: reports/figures/lstm_20261124_162339_727340_5932939d_loss.png
[pto_3_lstm_p]: reports/figures/lstm_20261124_170636_822840_bc64bbf4_predictions.png
[pto_3_lstm_l]: reports/figures/lstm_20261124_170636_822840_bc64bbf4_loss.png
[pto_3_2_lstm_p]: reports/figures/lstm_20261124_173018_077529_72b788cb_predictions.png
[pto_3_2_lstm_l]: reports/figures/lstm_20261124_173018_077529_72b788cb_loss.png
[pto_4_lstm]: reports/figures/comparacion_lstm_351658fc82a8464a882177b9cebb672f.png -->
