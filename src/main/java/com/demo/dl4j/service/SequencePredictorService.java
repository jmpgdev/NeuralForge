package com.demo.dl4j.service;

import lombok.extern.slf4j.Slf4j;
import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.layers.LSTM;
import org.deeplearning4j.nn.conf.layers.RnnOutputLayer;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.weights.WeightInit;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;
import org.springframework.stereotype.Service;

import java.util.*;

/**
 * 🔄 LSTM - PREDICCIÓN DE SECUENCIAS
 * 
 * LSTM (Long Short-Term Memory) es un tipo especial de red neuronal
 * diseñada para trabajar con SECUENCIAS (datos ordenados en el tiempo).
 * 
 * ¿Por qué LSTM?
 * -------------
 * Las redes feedforward (como las de XOR e Iris) no tienen "memoria".
 * Cada entrada se procesa de forma independiente.
 * 
 * Pero muchos problemas requieren contexto:
 * - Texto: "El banco está cerca del río" vs "El banco me cobró intereses"
 * - Series temporales: Precio de acciones, temperatura, etc.
 * - Audio: Reconocimiento de voz
 * 
 * ARQUITECTURA LSTM:
 * -----------------
 * Cada celda LSTM tiene "gates" (puertas) que controlan el flujo de información:
 * 
 *    ┌─────────────────────────────────────────┐
 *    │              CELDA LSTM                 │
 *    │  ┌─────┐ ┌─────┐ ┌─────┐              │
 *    │  │Forget│ │Input│ │Output│              │
 *    │  │ Gate │ │ Gate│ │ Gate │              │
 *    │  └──┬──┘ └──┬──┘ └──┬──┘              │
 *    │     │       │       │                   │
 *    │     ▼       ▼       ▼                   │
 *    │  ╔═════════════════════════╗           │
 *    │  ║    Cell State (memoria) ║───────────▶
 *    │  ╚═════════════════════════╝           │
 *    │                                         │
 *    └─────────────────────────────────────────┘
 *          ▲                           │
 *          │                           ▼
 *     [Entrada t]                [Salida t]
 * 
 * - Forget Gate: "¿Qué información anterior debo olvidar?"
 * - Input Gate: "¿Qué nueva información debo guardar?"
 * - Output Gate: "¿Qué parte de mi estado debo mostrar?"
 */
@Slf4j
@Service
public class SequencePredictorService {

    private MultiLayerNetwork model;
    private boolean isTrained = false;
    
    // Parámetros para normalización
    private double dataMin;
    private double dataMax;

    /**
     * Construye una red LSTM para predecir secuencias numéricas.
     */
    public Map<String, Object> buildNetwork(int hiddenUnits, double learningRate) {
        log.info("🔧 Construyendo LSTM con {} unidades ocultas...", hiddenUnits);

        MultiLayerConfiguration conf = new NeuralNetConfiguration.Builder()
            .seed(12345)
            .weightInit(WeightInit.XAVIER)
            .updater(new Adam(learningRate))
            .list()
            // CAPA LSTM
            // A diferencia de Dense, LSTM mantiene estado entre timesteps
            .layer(0, new LSTM.Builder()
                .nIn(1)                    // 1 feature por timestep
                .nOut(hiddenUnits)         // Unidades de memoria
                .activation(Activation.TANH)
                .build())
            // Segunda capa LSTM (stacked LSTM = más capacidad)
            .layer(1, new LSTM.Builder()
                .nIn(hiddenUnits)
                .nOut(hiddenUnits)
                .activation(Activation.TANH)
                .build())
            // Capa de salida para secuencias
            .layer(2, new RnnOutputLayer.Builder(LossFunctions.LossFunction.MSE)
                .nIn(hiddenUnits)
                .nOut(1)                   // Predecir 1 valor
                .activation(Activation.IDENTITY) // Sin transformación
                .build())
            .build();

        model = new MultiLayerNetwork(conf);
        model.init();
        model.setListeners(new ScoreIterationListener(100));

        Map<String, Object> result = new HashMap<>();
        result.put("architecture", String.format(
            "Input(1) -> LSTM(%d) -> LSTM(%d) -> RnnOutput(1)", 
            hiddenUnits, hiddenUnits));
        result.put("totalParameters", model.numParams());
        result.put("explanation", getLstmExplanation());
        
        return result;
    }

    /**
     * Entrena con una secuencia matemática.
     * 
     * Ejemplo: Predecir función seno
     * La red debe aprender el patrón de la onda sinusoidal.
     */
    public Map<String, Object> trainOnSineWave(int epochs, int sequenceLength) {
        if (model == null) {
            buildNetwork(50, 0.01);
        }

        // Generar datos de entrenamiento (función seno)
        int numSamples = 1000;
        double[] sineData = new double[numSamples];
        for (int i = 0; i < numSamples; i++) {
            sineData[i] = Math.sin(i * 0.1); // Onda sinusoidal
        }

        // Normalizar datos a [0, 1]
        dataMin = -1.0;
        dataMax = 1.0;
        double[] normalizedData = normalize(sineData);

        // Crear secuencias de entrenamiento
        List<DataSet> trainingData = createSequences(normalizedData, sequenceLength);
        
        log.info("🏋️ Entrenando LSTM con {} secuencias de longitud {}...", 
                trainingData.size(), sequenceLength);

        double initialLoss = 0;
        double finalLoss = 0;
        
        for (int epoch = 0; epoch < epochs; epoch++) {
            double epochLoss = 0;
            
            for (DataSet ds : trainingData) {
                model.fit(ds);
                epochLoss += model.score();
            }
            
            epochLoss /= trainingData.size();
            
            if (epoch == 0) initialLoss = epochLoss;
            if (epoch == epochs - 1) finalLoss = epochLoss;
            
            if (epoch % 50 == 0) {
                log.debug("Época {}: Loss promedio = {}", epoch, epochLoss);
            }
        }

        isTrained = true;

        // Hacer predicciones de prueba
        Map<String, Object> testPredictions = testPredictions(normalizedData, sequenceLength);

        Map<String, Object> result = new HashMap<>();
        result.put("epochs", epochs);
        result.put("sequenceLength", sequenceLength);
        result.put("numTrainingSequences", trainingData.size());
        result.put("initialLoss", initialLoss);
        result.put("finalLoss", finalLoss);
        result.put("testPredictions", testPredictions);
        result.put("explanation", getTrainingExplanation(sequenceLength));
        
        return result;
    }

    /**
     * Entrena con una secuencia personalizada.
     */
    public Map<String, Object> trainOnCustomSequence(double[] sequence, int epochs, int lookback) {
        if (model == null) {
            buildNetwork(32, 0.01);
        }

        // Normalizar
        dataMin = Double.MAX_VALUE;
        dataMax = Double.MIN_VALUE;
        for (double v : sequence) {
            dataMin = Math.min(dataMin, v);
            dataMax = Math.max(dataMax, v);
        }
        
        double[] normalizedData = normalize(sequence);
        List<DataSet> trainingData = createSequences(normalizedData, lookback);

        log.info("🏋️ Entrenando con secuencia personalizada...");

        for (int epoch = 0; epoch < epochs; epoch++) {
            for (DataSet ds : trainingData) {
                model.fit(ds);
            }
        }

        isTrained = true;

        Map<String, Object> result = new HashMap<>();
        result.put("epochs", epochs);
        result.put("lookback", lookback);
        result.put("sequenceLength", sequence.length);
        result.put("dataRange", Map.of("min", dataMin, "max", dataMax));
        
        return result;
    }

    /**
     * Predice el siguiente valor dado una secuencia.
     */
    public Map<String, Object> predict(double[] inputSequence) {
        if (!isTrained) {
            throw new IllegalStateException("El modelo no ha sido entrenado");
        }

        // Normalizar input
        double[] normalized = new double[inputSequence.length];
        for (int i = 0; i < inputSequence.length; i++) {
            normalized[i] = (inputSequence[i] - dataMin) / (dataMax - dataMin);
        }

        // Crear tensor 3D: [batch, features, timesteps]
        INDArray input = Nd4j.create(normalized)
            .reshape(1, 1, inputSequence.length);

        // Obtener predicción
        model.rnnClearPreviousState(); // Limpiar estado anterior
        INDArray output = model.output(input);
        
        // La salida es la predicción para cada timestep
        // Queremos la última (siguiente valor)
        double normalizedPrediction = output.getDouble(output.length() - 1);
        double prediction = denormalize(normalizedPrediction);

        Map<String, Object> result = new HashMap<>();
        result.put("inputSequence", inputSequence);
        result.put("predictedNextValue", prediction);
        result.put("normalizedPrediction", normalizedPrediction);
        result.put("explanation", getPredictionExplanation(inputSequence, prediction));
        
        return result;
    }

    /**
     * Genera múltiples predicciones hacia adelante.
     */
    public Map<String, Object> predictMultiple(double[] seedSequence, int stepsAhead) {
        if (!isTrained) {
            throw new IllegalStateException("El modelo no ha sido entrenado");
        }

        List<Double> predictions = new ArrayList<>();
        double[] currentSequence = seedSequence.clone();

        for (int i = 0; i < stepsAhead; i++) {
            Map<String, Object> pred = predict(currentSequence);
            double nextValue = (double) pred.get("predictedNextValue");
            predictions.add(nextValue);
            
            // Actualizar secuencia (deslizar ventana)
            double[] newSequence = new double[currentSequence.length];
            System.arraycopy(currentSequence, 1, newSequence, 0, currentSequence.length - 1);
            newSequence[newSequence.length - 1] = nextValue;
            currentSequence = newSequence;
        }

        Map<String, Object> result = new HashMap<>();
        result.put("seedSequence", seedSequence);
        result.put("predictions", predictions);
        result.put("stepsAhead", stepsAhead);
        result.put("explanation", """
            🔮 PREDICCIÓN MULTI-PASO:
            
            1. Se usa la secuencia semilla para predecir el siguiente valor
            2. El valor predicho se añade a la secuencia
            3. Se descarta el valor más antiguo (ventana deslizante)
            4. Se repite el proceso
            
            ⚠️ ADVERTENCIA: Los errores se acumulan!
            Cada predicción usa predicciones anteriores, así que
            las predicciones a largo plazo son menos confiables.
            """);
        
        return result;
    }

    // ============== Métodos auxiliares ==============

    private double[] normalize(double[] data) {
        double[] normalized = new double[data.length];
        for (int i = 0; i < data.length; i++) {
            normalized[i] = (data[i] - dataMin) / (dataMax - dataMin);
        }
        return normalized;
    }

    private double denormalize(double value) {
        return value * (dataMax - dataMin) + dataMin;
    }

    /**
     * Crea secuencias de entrenamiento usando ventana deslizante.
     * 
     * Ejemplo con sequenceLength=3:
     * Datos: [1, 2, 3, 4, 5, 6]
     * 
     * Secuencia 1: Input=[1,2,3], Label=[2,3,4]
     * Secuencia 2: Input=[2,3,4], Label=[3,4,5]
     * Secuencia 3: Input=[3,4,5], Label=[4,5,6]
     */
    private List<DataSet> createSequences(double[] data, int sequenceLength) {
        List<DataSet> sequences = new ArrayList<>();
        
        for (int i = 0; i < data.length - sequenceLength - 1; i++) {
            // Input: timesteps actuales
            double[] inputSeq = new double[sequenceLength];
            // Label: timesteps siguientes (shifted by 1)
            double[] labelSeq = new double[sequenceLength];
            
            for (int j = 0; j < sequenceLength; j++) {
                inputSeq[j] = data[i + j];
                labelSeq[j] = data[i + j + 1];
            }
            
            // Shape: [batch, features, timesteps]
            INDArray input = Nd4j.create(inputSeq).reshape(1, 1, sequenceLength);
            INDArray label = Nd4j.create(labelSeq).reshape(1, 1, sequenceLength);
            
            sequences.add(new DataSet(input, label));
        }
        
        return sequences;
    }

    private Map<String, Object> testPredictions(double[] data, int seqLen) {
        Map<String, Object> results = new HashMap<>();
        
        // Tomar algunas secuencias de prueba
        for (int i = 0; i < 3; i++) {
            int startIdx = 100 + i * 50;
            double[] testSeq = new double[seqLen];
            for (int j = 0; j < seqLen; j++) {
                testSeq[j] = denormalize(data[startIdx + j]);
            }
            
            double actual = denormalize(data[startIdx + seqLen]);
            Map<String, Object> pred = predict(testSeq);
            double predicted = (double) pred.get("predictedNextValue");
            
            results.put("test_" + i, Map.of(
                "inputEnd", testSeq[seqLen-1],
                "actual", actual,
                "predicted", predicted,
                "error", Math.abs(actual - predicted)
            ));
        }
        
        return results;
    }

    private String getLstmExplanation() {
        return """
            🧠 ANATOMÍA DE UNA CELDA LSTM:
            
            CELL STATE (Cta): La "cinta transportadora" que lleva información
            a través del tiempo. Puede mantener información por muchos pasos.
            
            FORGET GATE (ft): σ(Wf · [ht-1, xt] + bf)
            - Decide qué información del estado anterior descartar
            - Valor cercano a 0 = olvidar, cercano a 1 = recordar
            
            INPUT GATE (it): σ(Wi · [ht-1, xt] + bi)
            - Decide qué nueva información guardar
            - Trabaja con el "candidato" (C̃t)
            
            CANDIDATE VALUES (C̃t): tanh(Wc · [ht-1, xt] + bc)
            - Nuevos valores candidatos a ser añadidos al estado
            
            OUTPUT GATE (ot): σ(Wo · [ht-1, xt] + bo)
            - Decide qué partes del estado mostrar como salida
            
            ACTUALIZACIÓN DEL ESTADO:
            Ct = ft * Ct-1 + it * C̃t
            ht = ot * tanh(Ct)
            
            donde:
            - σ = sigmoid (valores entre 0 y 1)
            - * = multiplicación elemento a elemento
            - ht-1 = salida del paso anterior
            - xt = entrada actual
            """;
    }

    private String getTrainingExplanation(int seqLen) {
        return String.format("""
            📚 CÓMO APRENDE LA LSTM:
            
            DATOS DE ENTRENAMIENTO:
            - Tomamos secuencias de %d valores consecutivos
            - La etiqueta es la misma secuencia desplazada 1 posición
            - La red aprende a predecir "qué viene después"
            
            BACKPROPAGATION THROUGH TIME (BPTT):
            - Similar a backprop normal, pero "desenrollado" en el tiempo
            - El error se propaga hacia atrás a través de los timesteps
            - Los gradientes pueden explotar o desvanecerse (LSTM ayuda con esto)
            
            FUNCIÓN SENO:
            - Patrón periódico y suave
            - Ideal para demostrar que LSTM puede aprender dependencias
            - La red debe "recordar" dónde está en el ciclo
            """, seqLen);
    }

    private String getPredictionExplanation(double[] input, double prediction) {
        return String.format("""
            🔍 PROCESO DE PREDICCIÓN:
            
            1. INPUT: Secuencia de %d valores
               Último valor: %.4f
            
            2. PROCESAMIENTO:
               - Cada valor pasa secuencialmente por la LSTM
               - El estado se actualiza en cada paso
               - La LSTM "acumula contexto"
            
            3. OUTPUT: %.4f
               - Es la predicción del siguiente valor
               - Basado en el patrón aprendido de la secuencia
            
            La LSTM ha aprendido que después de ver esta secuencia,
            el siguiente valor más probable es %.4f
            """, input.length, input[input.length-1], prediction, prediction);
    }

    public boolean isTrained() {
        return isTrained;
    }
}
