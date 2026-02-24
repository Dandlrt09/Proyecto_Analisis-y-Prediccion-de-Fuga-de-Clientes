# Predicción de Fuga de Clientes (Churn Rate) en una Fintech o SaaS

Este proyecto tiene como objetivo analizar y predecir la fuga de clientes (Churn Rate) en una empresa de servicios, utilizando técnicas de Machine Learning.

## Contenido del Proyecto

El notebook `Main.ipynb` detalla los siguientes pasos:

1.  **Carga y Exploración de Datos (EDA):** Se carga el dataset de clientes y se realiza un análisis exploratorio para entender la distribución de la variable objetivo (Churn) y su relación con otras características como el tipo de contrato, servicio de internet, tiempo de permanencia (tenure) y cargos mensuales.
2.  **Preprocesamiento de Datos:** Se limpian y transforman los datos para el modelado. Esto incluye la eliminación de columnas irrelevantes, la codificación de variables categóricas (binarias, nominales y ordinales) a formatos numéricos.
3.  **Modelado con PyCaret:** Se utiliza la librería PyCaret para automatizar el proceso de búsqueda, entrenamiento y ajuste del mejor modelo de clasificación. Se configura PyCaret para manejar el desbalance de clases, normalizar y transformar los datos.
4.  **Selección y Ajuste del Modelo:** Se comparan diferentes modelos de clasificación y se selecciona el AdaBoost Classifier como el mejor candidato, optimizando su rendimiento para la métrica `Recall`.
5.  **Evaluación y Finalización del Modelo:** Se evalúa el modelo AdaBoost mediante métricas como la matriz de confusión y la importancia de las características. Finalmente, el modelo entrenado se guarda para su uso futuro (`Final model Ada.pkl`).

## Conclusiones Clave

*   Se construyó un modelo AdaBoost Classifier para predecir la fuga de clientes.
*   El modelo alcanzó un `Recall` del 63.85%, lo que significa que es capaz de identificar aproximadamente 7 de cada 10 clientes que finalmente abandonarán la empresa. Esta capacidad permite a la empresa tomar acciones preventivas.
*   Los principales factores que contribuyen a la fuga de clientes son:
    *   Clientes con poco tiempo en la empresa (nuevos clientes).
    *   Clientes con cargos mensuales altos.
    *   Clientes con contratos mes a mes.
    *   Clientes que no tienen soporte técnico.