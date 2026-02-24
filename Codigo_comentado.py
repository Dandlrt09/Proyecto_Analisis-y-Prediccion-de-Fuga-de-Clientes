# =============================================================================
# PROYECTO: ANÁLISIS DE CHURN (FUGA DE CLIENTES) - TELECOMUNICACIONES
# =============================================================================
# Objetivo: Predecir qué clientes van a abandonar la empresa
# Dataset: Telco Customer Churn (clientes de telecomunicación)
# Tipo de problema: Clasificación binaria (Sí/No se fue)

# =============================================================================
# 1. IMPORTACIONES - Bibliotecas necesarias
# =============================================================================
# pandas: manejo de dataframes y manipulación de datos
# numpy: cálculos matemáticos y operaciones numéricas  
# matplotlib y seaborn: visualizaciones y gráficos
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# =============================================================================
# 2. CARGAR DATOS - Lectura del archivo CSV
# =============================================================================
# Leemos el dataset de Telco Customer Churn
data = pd.read_csv("Dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Mostramos las primeras 5 filas para verificar que se cargó bien
data.head(5)


# =============================================================================
# 3. EXPLORACIÓN INICIAL - Entender nuestros datos
# =============================================================================
# .info() nos dice:
# - Cuántas filas y columnas tenemos
# - Qué tipo de datos tiene cada columna
# - Si hay valores faltantes
data.info()

# .describe() nos da estadísticas de columnas numéricas:
# - Media, mediana, mínimo, máximo, etc.
data.describe()

# =============================================================================
# 3.1 ANALIZAR LA VARIABLE OBJETIVO (TARGET)
# =============================================================================
# Churn es nuestra variable a predecir: ¿el cliente se fue o no?
# Vemos la proporción: 73% No Churn, 27% Churn
# NOTA: Hay desbalanceo de clases - más clientes se quedaron que se fueron
print(data["Churn"].value_counts(normalize=True) * 100)


# =============================================================================
# 4. LIMPIEZA DE DATOS
# =============================================================================

# 4.1 ELIMINAR COLUMNAS INÚTILES
# customerID es solo un identificador único para cada cliente
# No nos ayuda a predecir churn (es como contar quantos dedos tiene cada persona)
data.drop("customerID", axis=1, inplace=True)

# =============================================================================
# 5. TRANSFORMACIÓN DE VARIABLES (ENCODING)
# =============================================================================
# Los modelos ML solo entienden números,，所以我们要把 texto a números

# 5.1 VARIABLE GÉNERO: binaria (Female/Male → 0/1)
data["gender"] = data["gender"].map({"Female": 0, "Male": 1}) 

# 5.2 OTRAS VARIABLES BINARIAS: Sí/No → 1/0
# Partner (pareja), Dependents (dependientes), PhoneService, PaperlessBilling, Churn
binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"]
for col in binary_cols:
    data[col] = data[col].map({"Yes": 1, "No": 0})

# 5.3 VARIABLES CATEGÓRICAS CON VARIOS VALORES: One-Hot Encoding
# Creamos columnas nuevas para cada categoría (excepto una para evitar redundancia)
# InternetService: DSL, Fiber optic, No → 2 columnas nuevas
# PaymentMethod: 4 tipos → 3 columnas nuevas
# MultipleLines, OnlineSecurity, etc: misma lógica
onehot_cols = ["InternetService", "PaymentMethod", "MultipleLines", 
               "OnlineSecurity", "OnlineBackup", "DeviceProtection", 
               "TechSupport", "StreamingTV", "StreamingMovies"]
data = pd.get_dummies(data, columns=onehot_cols, drop_first=True)

# 5.4 CONTRATO: Ordinal Encoding (tiene orden natural)
# Month-to-month (0) < One year (1) < Two year (2)
# Los clientes con contrato más largo tienden a quedarse más
data["Contract"] = data["Contract"].map({"Month-to-month": 0, "One year": 1, "Two year": 2})


# =============================================================================
# 6. MODELADO CON PYCARET - Encontrar el mejor modelo
# =============================================================================
# PyCaret automatiza el proceso de probar muchos modelos
# Configuramos el entorno con varios preprocesamientos automáticos

from pycaret.classification import *

# setup() prepara los datos:
# - fix_imbalance=True: Usa SMOTE para balancear clases (crea datos sintéticos)
# - normalize=True: Normaliza valores (escala 0-1 o similar)
# - transformation=True: Transforma datos para mejor distribución
s = setup(data = data,
          target = "Churn",
          session_id = 123,
          fix_imbalance= True,   
          normalize= True,      
          transformation= True,)


# =============================================================================
# 7. COMPARAR MODELOS - Encontrar el mejor algoritmo
# =============================================================================
# compare_models() prueba automáticamente muchos algoritmos:
# Random Forest, AdaBoost, XGBoost, Logistic Regression, etc.
# Los ranking por Accuracy, AUC, Recall, F1, etc.
best_model = compare_models()


# =============================================================================
# 8. CREAR Y AFINAR MODELO - AdaBoost
# =============================================================================
# Elegimos AdaBoost aunque Random Forest tuvo mejor Accuracy
# ¿Por qué? Porque priorizamos RECALL (detectar más clientes que se van)
# En problemas de CHURN, es mejor detectar posibles fugas (recall alto)
# aunque tengamos algunos falsos positivos

# Creamos el modelo base
ada = create_model("ada")

# tune_model() busca los mejores hiperparámetros
# optimize="Recall" significa que prioriza maximizar el recall
tuned_ada = tune_model(ada, optimize="Recall")


# =============================================================================
# 9. EVALUACIÓN DEL MODELO
# =============================================================================
# 9.1 Matriz de confusión: Muestra predicciones correctas vs errores
plot_model(ada, plot="confusion_matrix")

# 9.2 Importancia de características: ¿qué variables influyen más en churn?
plot_model(ada, plot="feature")


# =============================================================================
# 10. GUARDAR MODELO - Para usarlo después
# =============================================================================
# finalize_model() entrena con TODOS los datos disponibles
# save_model() guarda el modelo en un archivo .pkl
final_ada = finalize_model(ada)
save_model(final_ada, "Final model Ada")


# =============================================================================
# RESULTADOS FINALES (Métricas del modelo):
# =============================================================================
# Accuracy: 66.63% - Precisión general
# AUC-ROC: 72.16% - Capacidad de distinguir entre clases
# Recall: 63.85% - De cada 10 clientes que se van, detectamos 7 ✓
# Precision: 42.65% - De los que dijimos que se van, 4 sí se van
# F1-Score: 50.25% - Media armónica de precision y recall
