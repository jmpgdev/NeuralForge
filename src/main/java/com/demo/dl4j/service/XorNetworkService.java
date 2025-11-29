package com.demo.dl4j.service;

import lombok.extern.slf4j.Slf4j;
import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.layers.DenseLayer;
import org.deeplearning4j.nn.conf.layers.OutputLayer;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.weights.WeightInit;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Sgd;
import org.nd4j.linalg.lossfunctions.LossFunctions;
import org.springframework.stereotype.Service;

import java.util.HashMap;
import java.util.Map;

/**
 * 🧠 SERVICIO XOR - ENTENDIENDO LOS FUNDAMENTOS
 * 
 * ¿Por qué XOR es importante?
 * ---------------------------
 * XOR (OR exclusivo) es un problema que NO puede resolver una red neuronal
 * de una sola capa (perceptrón simple). Necesitas al menos una capa oculta.
 * 
 * Tabla de verdad XOR:
 *   0 XOR 0 = 0
 *   0 XOR 1 = 1
 *   1 XOR 0 = 1
 *   1 XOR 1 = 0
 * 
 * Esto es "no linealmente separable", lo que significa que no puedes
 * dibujar una línea recta que separe los 0s de los 1s en un gráfico.
 * 
 * ARQUITECTURA DE LA RED:
 * ----------------------
 *    Entrada (2 neuronas)     Capa Oculta (4 neuronas)     Salida (1 neurona)
 *         [x1] ─────────────────────┐
 *                    ╲              │
 *                     ╲    [h1]─────┤
 *                      ╲   [h2]─────┼────────▶ [output]
 *                       ╲  [h3]─────┤
 *         [x2] ──────────╲ [h4]─────┘
 *                         ╲
 * 
 * La capa oculta permite crear "combinaciones" de las entradas que
 * sí son linealmente separables.
 */
@Slf4j
@Service
public class XorNetworkService {

    private MultiLayerNetwork model;
    private boolean isTrained = false;

    /**
     * Construye la arquitectura de la red neuronal.
     * 
     * CONCEPTOS CLAVE:
     * - WeightInit: Cómo se inicializan los pesos (XAVIER es bueno para sigmoid/tanh)
     * - Activation: Función que introduce no-linealidad
     * - LossFunction: Cómo medimos el error
     * - Updater (SGD): Algoritmo de optimización
     */
    public Map<String, Object> buildNetwork(double learningRate) {
        log.info("🔧 Construyendo red neuronal XOR con learning rate: {}", learningRate);

        MultiLayerConfiguration conf = new NeuralNetConfiguration.Builder()
            // SEED: Para reproducibilidad (mismos resultados cada vez)
            .seed(12345)
            // WEIGHT INIT: Xavier es bueno para activaciones sigmoideas
            // Inicializa pesos de forma que las varianzas se mantengan
            .weightInit(WeightInit.XAVIER)
            // UPDATER: Stochastic Gradient Descent
            // El learning rate controla qué tan grandes son los "pasos"
            // - Muy alto: puede no converger (saltar el mínimo)
            // - Muy bajo: converge muy lento
            .updater(new Sgd(learningRate))
            .list()
            // CAPA OCULTA: 4 neuronas con activación RELU
            // ReLU = max(0, x) - Simple pero efectivo
            .layer(0, new DenseLayer.Builder()
                .nIn(2)          // 2 entradas (los dos bits de XOR)
                .nOut(4)         // 4 neuronas ocultas
                .activation(Activation.RELU)
                .build())
            // CAPA DE SALIDA: 1 neurona con SIGMOID
            // Sigmoid convierte cualquier valor a rango [0,1]
            // Perfecto para clasificación binaria
            .layer(1, new OutputLayer.Builder(LossFunctions.LossFunction.MSE)
                .nIn(4)          // Recibe de las 4 neuronas ocultas
                .nOut(1)         // 1 salida (0 o 1)
                .activation(Activation.SIGMOID)
                .build())
            .build();

        model = new MultiLayerNetwork(conf);
        model.init();
        
        // Listener para ver el progreso del entrenamiento
        model.setListeners(new ScoreIterationListener(100));

        Map<String, Object> result = new HashMap<>();
        result.put("architecture", "Input(2) -> Dense(4, ReLU) -> Output(1, Sigmoid)");
        result.put("totalParameters", model.numParams());
        result.put("learningRate", learningRate);
        result.put("lossFunction", "Mean Squared Error (MSE)");
        result.put("explanation", getArchitectureExplanation());
        
        log.info("✅ Red construida con {} parámetros", model.numParams());
        return result;
    }

    /**
     * Entrena la red con los datos de XOR.
     * 
     * BACKPROPAGATION explicado:
     * 1. Forward pass: Calcula la predicción
     * 2. Calcula el error (loss)
     * 3. Backward pass: Propaga el error hacia atrás
     * 4. Actualiza los pesos usando el gradiente
     */
    public Map<String, Object> train(int epochs) {
        if (model == null) {
            buildNetwork(0.1);
        }

        // Datos de entrenamiento XOR
        // Cada fila es un ejemplo: [entrada1, entrada2]
        INDArray input = Nd4j.create(new double[][] {
            {0, 0},
            {0, 1},
            {1, 0},
            {1, 1}
        });

        // Etiquetas esperadas (ground truth)
        INDArray labels = Nd4j.create(new double[][] {
            {0},  // 0 XOR 0 = 0
            {1},  // 0 XOR 1 = 1
            {1},  // 1 XOR 0 = 1
            {0}   // 1 XOR 1 = 0
        });

        DataSet trainingData = new DataSet(input, labels);

        log.info("🏋️ Iniciando entrenamiento por {} épocas...", epochs);
        
        double initialLoss = model.score(trainingData);
        
        // Entrenar época por época
        for (int i = 0; i < epochs; i++) {
            model.fit(trainingData);
            
            if (i % 200 == 0) {
                double currentLoss = model.score(trainingData);
                log.debug("Época {}: Loss = {}", i, currentLoss);
            }
        }

        double finalLoss = model.score(trainingData);
        isTrained = true;

        Map<String, Object> result = new HashMap<>();
        result.put("epochs", epochs);
        result.put("initialLoss", initialLoss);
        result.put("finalLoss", finalLoss);
        result.put("improvement", String.format("%.2f%%", (1 - finalLoss/initialLoss) * 100));
        result.put("predictions", getPredictions());
        result.put("explanation", getTrainingExplanation(epochs));
        
        log.info("✅ Entrenamiento completado. Loss: {} -> {}", initialLoss, finalLoss);
        return result;
    }

    /**
     * Realiza predicciones con la red entrenada.
     */
    public Map<String, Object> predict(double x1, double x2) {
        if (!isTrained) {
            throw new IllegalStateException("El modelo no ha sido entrenado aún");
        }

        INDArray input = Nd4j.create(new double[] {x1, x2}).reshape(1, 2);
        INDArray output = model.output(input);
        
        double rawPrediction = output.getDouble(0);
        int binaryPrediction = rawPrediction > 0.5 ? 1 : 0;
        int expectedXor = (int)x1 ^ (int)x2;

        Map<String, Object> result = new HashMap<>();
        result.put("input", new double[] {x1, x2});
        result.put("rawOutput", rawPrediction);
        result.put("prediction", binaryPrediction);
        result.put("expected", expectedXor);
        result.put("correct", binaryPrediction == expectedXor);
        result.put("confidence", Math.abs(rawPrediction - 0.5) * 2); // Qué tan seguro está
        
        return result;
    }

    /**
     * Obtiene predicciones para todos los casos XOR.
     */
    private Map<String, Object> getPredictions() {
        Map<String, Object> predictions = new HashMap<>();
        
        double[][] inputs = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
        int[] expected = {0, 1, 1, 0};
        
        INDArray allInputs = Nd4j.create(inputs);
        INDArray outputs = model.output(allInputs);
        
        for (int i = 0; i < 4; i++) {
            double raw = outputs.getDouble(i);
            int pred = raw > 0.5 ? 1 : 0;
            String key = String.format("%.0f XOR %.0f", inputs[i][0], inputs[i][1]);
            predictions.put(key, Map.of(
                "raw", String.format("%.4f", raw),
                "predicted", pred,
                "expected", expected[i],
                "correct", pred == expected[i]
            ));
        }
        
        return predictions;
    }

    /**
     * Inspecciona los pesos de la red (para entender qué aprendió).
     */
    public Map<String, Object> inspectWeights() {
        if (model == null) {
            throw new IllegalStateException("No hay modelo construido");
        }

        Map<String, Object> weights = new HashMap<>();
        
        // Pesos de la capa 0 (entrada -> oculta)
        INDArray w0 = model.getLayer(0).getParam("W");
        INDArray b0 = model.getLayer(0).getParam("b");
        
        // Pesos de la capa 1 (oculta -> salida)
        INDArray w1 = model.getLayer(1).getParam("W");
        INDArray b1 = model.getLayer(1).getParam("b");

        weights.put("layer0_weights_shape", w0.shape());
        weights.put("layer0_bias_shape", b0.shape());
        weights.put("layer1_weights_shape", w1.shape());
        weights.put("layer1_bias_shape", b1.shape());
        
        weights.put("explanation", """
            📊 ANATOMÍA DE LOS PESOS:
            
            Capa 0 (Input -> Hidden):
            - Weights: matriz 2x4 (2 entradas × 4 neuronas ocultas)
            - Bias: vector de 4 (uno por neurona oculta)
            
            Capa 1 (Hidden -> Output):
            - Weights: matriz 4x1 (4 neuronas ocultas × 1 salida)
            - Bias: escalar (para la neurona de salida)
            
            Cada peso representa la "fuerza" de una conexión.
            El entrenamiento ajusta estos valores para minimizar el error.
            """);
        
        return weights;
    }

    private String getArchitectureExplanation() {
        return """
            🎓 EXPLICACIÓN DE LA ARQUITECTURA:
            
            1. CAPA DE ENTRADA (2 neuronas):
               - Recibe los dos bits del XOR
               - No tiene pesos propios, solo pasa los datos
            
            2. CAPA OCULTA (4 neuronas con ReLU):
               - ReLU(x) = max(0, x)
               - Introduce NO-LINEALIDAD (crucial para XOR)
               - 4 neuronas pueden aprender diferentes "características"
               - Parámetros: 2×4 pesos + 4 biases = 12
            
            3. CAPA DE SALIDA (1 neurona con Sigmoid):
               - Sigmoid(x) = 1 / (1 + e^(-x))
               - Comprime salida a [0, 1] (probabilidad)
               - MSE mide qué tan lejos está de la etiqueta
               - Parámetros: 4×1 pesos + 1 bias = 5
            
            TOTAL: 17 parámetros entrenables
            """;
    }

    private String getTrainingExplanation(int epochs) {
        return String.format("""
            🏋️ EXPLICACIÓN DEL ENTRENAMIENTO:
            
            Se ejecutaron %d épocas (una época = ver todos los datos una vez).
            
            En cada época:
            1. FORWARD PASS: Los datos pasan por la red
               input -> hidden (ReLU) -> output (Sigmoid)
            
            2. CÁLCULO DEL ERROR (Loss):
               MSE = promedio((predicción - real)²)
            
            3. BACKPROPAGATION:
               - Se calcula el gradiente del error respecto a cada peso
               - Usando la regla de la cadena del cálculo
            
            4. ACTUALIZACIÓN DE PESOS:
               peso_nuevo = peso_viejo - learning_rate × gradiente
            
            Si el loss bajó significativamente, ¡la red aprendió XOR!
            """, epochs);
    }

    public boolean isTrained() {
        return isTrained;
    }
}
