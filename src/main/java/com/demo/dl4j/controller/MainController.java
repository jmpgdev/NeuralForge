package com.demo.dl4j.controller;

import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 📚 CONTROLADOR PRINCIPAL
 * 
 * Punto de entrada con documentación y guía de aprendizaje.
 */
@RestController
@RequestMapping("/api")
public class MainController {

    @GetMapping
    public ResponseEntity<Map<String, Object>> index() {
        Map<String, Object> response = new LinkedHashMap<>();
        
        response.put("title", "🧠 Deeplearning4J + Spring Boot - Prueba de Concepto");
        response.put("version", "1.0.0");
        
        response.put("description", """
            Esta PoC te enseña los conceptos fundamentales del Deep Learning
            a través de 3 ejemplos progresivos que puedes explorar via API REST.
            """);

        // Guía de aprendizaje
        Map<String, Object> learningPath = new LinkedHashMap<>();
        
        learningPath.put("1_xor", Map.of(
            "titulo", "🎯 Problema XOR - Fundamentos",
            "conceptos", new String[] {
                "Redes feedforward",
                "Capas ocultas y no-linealidad",
                "Backpropagation",
                "Learning rate",
                "Función de pérdida (MSE)"
            },
            "endpoint", "/api/xor/info",
            "pasos", new String[] {
                "1. GET /api/xor/info - Entender el problema",
                "2. POST /api/xor/build - Construir la red",
                "3. POST /api/xor/train - Entrenar",
                "4. GET /api/xor/predict - Probar predicciones",
                "5. GET /api/xor/weights - Inspeccionar pesos"
            }
        ));
        
        learningPath.put("2_iris", Map.of(
            "titulo", "🌸 Clasificador Iris - Clasificación Multiclase",
            "conceptos", new String[] {
                "Clasificación multiclase",
                "Softmax y probabilidades",
                "Cross-entropy loss",
                "One-hot encoding",
                "Train/Test split",
                "Métricas (Accuracy, Precision, Recall, F1)"
            },
            "endpoint", "/api/iris/info",
            "pasos", new String[] {
                "1. GET /api/iris/info - Entender el dataset",
                "2. GET /api/iris/examples - Ver ejemplos por clase",
                "3. POST /api/iris/build - Construir clasificador",
                "4. POST /api/iris/train - Entrenar y evaluar",
                "5. GET /api/iris/classify - Clasificar nuevas flores"
            }
        ));
        
        learningPath.put("3_lstm", Map.of(
            "titulo", "🔄 LSTM - Predicción de Secuencias",
            "conceptos", new String[] {
                "Redes recurrentes (RNN)",
                "LSTM y memoria a largo plazo",
                "Gates (forget, input, output)",
                "Backpropagation Through Time",
                "Series temporales",
                "Predicción multi-step"
            },
            "endpoint", "/api/sequence/info",
            "pasos", new String[] {
                "1. GET /api/sequence/info - Entender LSTM",
                "2. POST /api/sequence/build - Construir red",
                "3. POST /api/sequence/train/sine - Entrenar con seno",
                "4. POST /api/sequence/predict - Predecir siguiente valor",
                "5. POST /api/sequence/predict/multiple - Predecir múltiples pasos"
            }
        ));
        
        response.put("learningPath", learningPath);
        
        // Conceptos clave explicados
        response.put("keyConceptsQuickReference", Map.of(
            "activation_functions", Map.of(
                "ReLU", "max(0, x) - Simple, efectivo, evita gradiente desvaneciente",
                "Sigmoid", "1/(1+e^-x) - Salida [0,1], bueno para probabilidades binarias",
                "Tanh", "Salida [-1,1], centrado en cero",
                "Softmax", "Convierte vector a probabilidades que suman 1"
            ),
            "loss_functions", Map.of(
                "MSE", "Mean Squared Error - Para regresión",
                "CrossEntropy", "Para clasificación - Penaliza predicciones incorrectas seguras"
            ),
            "optimizers", Map.of(
                "SGD", "Stochastic Gradient Descent - Simple pero efectivo",
                "Adam", "Adaptive Moment Estimation - Learning rate adaptativo"
            ),
            "regularization", Map.of(
                "Dropout", "Desactiva neuronas aleatoriamente durante entrenamiento",
                "L2", "Penaliza pesos grandes"
            )
        ));
        
        // Tips
        response.put("tips", new String[] {
            "💡 Empieza con XOR para entender los fundamentos",
            "💡 Observa cómo el loss disminuye durante el entrenamiento",
            "💡 Experimenta con diferentes learning rates",
            "💡 Compara las predicciones antes y después de entrenar",
            "💡 Lee las explicaciones que devuelve cada endpoint"
        });
        
        return ResponseEntity.ok(response);
    }

    @GetMapping("/glossary")
    public ResponseEntity<Map<String, String>> glossary() {
        Map<String, String> glossary = new LinkedHashMap<>();
        
        glossary.put("Epoch", "Una pasada completa por todos los datos de entrenamiento");
        glossary.put("Batch", "Subconjunto de datos procesados juntos");
        glossary.put("Learning Rate", "Tamaño del paso en la actualización de pesos");
        glossary.put("Loss/Error", "Medida de qué tan mal está la predicción");
        glossary.put("Gradient", "Dirección de máximo incremento del error");
        glossary.put("Backpropagation", "Algoritmo para calcular gradientes capa por capa");
        glossary.put("Weight", "Parámetro aprendible que multiplica la entrada");
        glossary.put("Bias", "Parámetro aprendible que se suma (threshold)");
        glossary.put("Neuron", "Unidad que suma entradas ponderadas y aplica activación");
        glossary.put("Layer", "Grupo de neuronas que operan en paralelo");
        glossary.put("Hidden Layer", "Capa entre entrada y salida");
        glossary.put("Activation Function", "Función no-lineal aplicada a la salida de una neurona");
        glossary.put("Overfitting", "Modelo memoriza datos en vez de generalizar");
        glossary.put("Underfitting", "Modelo muy simple para capturar patrones");
        glossary.put("Forward Pass", "Calcular la predicción de entrada a salida");
        glossary.put("Backward Pass", "Propagar el error de salida a entrada");
        glossary.put("Tensor", "Array multidimensional (generalización de matriz)");
        glossary.put("Feature", "Variable de entrada individual");
        glossary.put("Label", "Valor esperado (ground truth)");
        glossary.put("Inference", "Usar modelo entrenado para predecir");
        
        return ResponseEntity.ok(glossary);
    }

    @GetMapping("/health")
    public ResponseEntity<Map<String, Object>> health() {
        return ResponseEntity.ok(Map.of(
            "status", "UP",
            "dl4j", "Ready",
            "message", "Sistema listo para experimentar con Deep Learning"
        ));
    }
}
