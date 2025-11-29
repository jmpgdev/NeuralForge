# 🧠 NeuralForge - Deeplearning4J + Spring Boot

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Una prueba de concepto educativa que te enseña los fundamentos del Deep Learning usando **Deeplearning4J** integrado con **Spring Boot**.

## 📋 Contenido

- [Introducción](#introducción)
- [Requisitos](#requisitos)
- [Instalación](#instalación)
- [Arquitectura](#arquitectura)
- [Ejemplos Incluidos](#ejemplos-incluidos)
- [API Reference](#api-reference)
- [Conceptos Clave](#conceptos-clave)
- [Experimentación](#experimentación)

## 🎯 Introducción

Esta PoC está diseñada para aprender los **entresijos** del Deep Learning de forma práctica:

1. **XOR Network**: Entiende por qué necesitamos capas ocultas y no-linealidad
2. **Iris Classifier**: Aprende clasificación multiclase con Softmax
3. **LSTM Predictor**: Descubre cómo las redes recurrentes procesan secuencias

Cada ejemplo incluye **explicaciones detalladas** en las respuestas de la API.

## 🔧 Requisitos

- Java 17+
- Maven 3.6+
- ~2GB de RAM (DL4J es bastante exigente)

## 🚀 Instalación

```bash
# Clonar o copiar el proyecto
cd dl4j-demo

# Compilar (la primera vez descarga muchas dependencias)
mvn clean package -DskipTests

# Ejecutar
mvn spring-boot:run

# O ejecutar el JAR
java -jar target/dl4j-demo-1.0.0.jar
```

La aplicación estará disponible en `http://localhost:8080`

## 🏗️ Arquitectura

```
dl4j-demo/
├── src/main/java/com/demo/dl4j/
│   ├── Dl4jDemoApplication.java    # Punto de entrada
│   ├── controller/
│   │   ├── MainController.java     # Índice y documentación
│   │   ├── XorController.java      # API del problema XOR
│   │   ├── IrisController.java     # API del clasificador Iris
│   │   └── SequenceController.java # API de predicción LSTM
│   └── service/
│       ├── XorNetworkService.java       # Lógica de red XOR
│       ├── IrisClassifierService.java   # Lógica de clasificación
│       └── SequencePredictorService.java # Lógica LSTM
└── src/main/resources/
    └── application.yml             # Configuración
```

## 📚 Ejemplos Incluidos

### 1️⃣ Problema XOR - Los Fundamentos

**¿Por qué es importante?**
- XOR no es linealmente separable
- Un perceptrón simple (1 capa) NO puede resolverlo
- Demuestra por qué necesitamos capas ocultas

**Arquitectura:**
```
Input(2) → Dense(4, ReLU) → Output(1, Sigmoid)
```

**Flujo de uso:**
```bash
# 1. Ver información
curl http://localhost:8080/api/xor/info

# 2. Construir la red
curl -X POST "http://localhost:8080/api/xor/build?learningRate=0.1"

# 3. Entrenar
curl -X POST "http://localhost:8080/api/xor/train?epochs=1000"

# 4. Predecir
curl "http://localhost:8080/api/xor/predict?x1=0&x2=1"
# Debería devolver 1 (0 XOR 1 = 1)

# 5. Inspeccionar pesos
curl http://localhost:8080/api/xor/weights
```

### 2️⃣ Clasificador de Iris - Multiclase

**Dataset:**
- 150 flores, 3 especies (Setosa, Versicolor, Virginica)
- 4 features: longitud/ancho del sépalo y pétalo

**Arquitectura:**
```
Input(4) → Dense(10, ReLU) → Dense(10, ReLU) → Output(3, Softmax)
```

**Flujo de uso:**
```bash
# 1. Ver información y ejemplos
curl http://localhost:8080/api/iris/info
curl http://localhost:8080/api/iris/examples

# 2. Construir y entrenar
curl -X POST "http://localhost:8080/api/iris/build?learningRate=0.01"
curl -X POST "http://localhost:8080/api/iris/train?epochs=500"

# 3. Clasificar una flor
curl "http://localhost:8080/api/iris/classify?sepalLength=5.1&sepalWidth=3.5&petalLength=1.4&petalWidth=0.2"
# Probablemente Setosa (pétalos pequeños)
```

### 3️⃣ LSTM - Predicción de Secuencias

**¿Qué es LSTM?**
- Long Short-Term Memory
- Tipo de RNN con "memoria" a largo plazo
- Ideal para secuencias y series temporales

**Arquitectura:**
```
Input(1) → LSTM(50) → LSTM(50) → RnnOutput(1)
```

**Flujo de uso:**
```bash
# 1. Ver información
curl http://localhost:8080/api/sequence/info

# 2. Entrenar con función seno
curl -X POST "http://localhost:8080/api/sequence/train/sine?epochs=100&sequenceLength=20"

# 3. Predecir siguiente valor
curl -X POST http://localhost:8080/api/sequence/predict \
  -H "Content-Type: application/json" \
  -d '{"sequence": [0.0, 0.1, 0.2, 0.3, 0.4]}'

# 4. Predecir múltiples pasos
curl -X POST "http://localhost:8080/api/sequence/predict/multiple?stepsAhead=10" \
  -H "Content-Type: application/json" \
  -d '{"sequence": [0.0, 0.1, 0.2, 0.3, 0.4]}'
```

## 📖 API Reference

### Índice Principal

| Método | Endpoint | Descripción |
|--------|----------|-------------|
| GET | `/api` | Documentación y guía de aprendizaje |
| GET | `/api/glossary` | Glosario de términos de ML |
| GET | `/api/health` | Estado del sistema |

### XOR API

| Método | Endpoint | Descripción |
|--------|----------|-------------|
| GET | `/api/xor/info` | Información del problema |
| POST | `/api/xor/build?learningRate=0.1` | Construir red |
| POST | `/api/xor/train?epochs=1000` | Entrenar |
| GET | `/api/xor/predict?x1=0&x2=1` | Predecir |
| GET | `/api/xor/weights` | Ver pesos |

### Iris API

| Método | Endpoint | Descripción |
|--------|----------|-------------|
| GET | `/api/iris/info` | Información del dataset |
| GET | `/api/iris/examples` | Ejemplos por especie |
| POST | `/api/iris/build?learningRate=0.01` | Construir clasificador |
| POST | `/api/iris/train?epochs=500` | Entrenar |
| GET | `/api/iris/classify?sepalLength=...` | Clasificar flor |

### Sequence/LSTM API

| Método | Endpoint | Descripción |
|--------|----------|-------------|
| GET | `/api/sequence/info` | Información de LSTM |
| POST | `/api/sequence/build?hiddenUnits=50` | Construir LSTM |
| POST | `/api/sequence/train/sine?epochs=100` | Entrenar con seno |
| POST | `/api/sequence/train/custom` | Entrenar con datos propios |
| POST | `/api/sequence/predict` | Predecir siguiente valor |
| POST | `/api/sequence/predict/multiple?stepsAhead=10` | Predecir múltiples |

## 🧮 Conceptos Clave

### Funciones de Activación

| Función | Fórmula | Uso |
|---------|---------|-----|
| **ReLU** | max(0, x) | Capas ocultas (default) |
| **Sigmoid** | 1/(1+e⁻ˣ) | Clasificación binaria |
| **Tanh** | (eˣ-e⁻ˣ)/(eˣ+e⁻ˣ) | LSTM, RNN |
| **Softmax** | eˣⁱ/Σeˣʲ | Clasificación multiclase |

### Funciones de Pérdida

| Función | Uso |
|---------|-----|
| **MSE** | Regresión, predicción numérica |
| **Cross-Entropy** | Clasificación |

### Optimizadores

| Optimizador | Descripción |
|-------------|-------------|
| **SGD** | Básico, requiere ajustar learning rate |
| **Adam** | Adaptativo, funciona bien "out of the box" |

## 🔬 Experimentación

### Experimenta con XOR:

```bash
# ¿Qué pasa con learning rate muy alto?
curl -X POST "http://localhost:8080/api/xor/build?learningRate=1.0"
curl -X POST "http://localhost:8080/api/xor/train?epochs=1000"

# ¿Y muy bajo?
curl -X POST "http://localhost:8080/api/xor/build?learningRate=0.001"
curl -X POST "http://localhost:8080/api/xor/train?epochs=1000"
```

### Experimenta con Iris:

```bash
# ¿Cómo afecta el número de épocas a las métricas?
curl -X POST "http://localhost:8080/api/iris/train?epochs=50"
curl -X POST "http://localhost:8080/api/iris/train?epochs=500"
curl -X POST "http://localhost:8080/api/iris/train?epochs=5000"
```

### Experimenta con LSTM:

```bash
# Entrena con tus propios datos
curl -X POST http://localhost:8080/api/sequence/train/custom \
  -H "Content-Type: application/json" \
  -d '{
    "sequence": [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144],
    "epochs": 300,
    "lookback": 5
  }'
```

## 📝 Notas

- **Primera ejecución**: Maven descargará ~200MB de dependencias de DL4J
- **Memoria**: DL4J usa backends nativos (OpenBLAS), puede requerir bastante RAM
- **CPU vs GPU**: Esta PoC usa CPU. Para GPU, cambiar dependencia a `nd4j-cuda-*`

## 🎓 Siguientes Pasos

Una vez domines estos ejemplos, puedes explorar:

1. **Convolutional Networks (CNN)** para imágenes
2. **Autoencoders** para compresión/generación
3. **Transfer Learning** usando modelos pre-entrenados
4. **Regularización** (Dropout, L2) para evitar overfitting
5. **Early Stopping** para optimizar entrenamiento

---

## 📄 Licencia

Este proyecto está bajo la [Licencia MIT](LICENSE). Puedes usarlo, modificarlo y distribuirlo libremente.

---

**¡Happy Learning! 🚀**
