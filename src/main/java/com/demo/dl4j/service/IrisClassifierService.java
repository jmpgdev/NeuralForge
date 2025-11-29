package com.demo.dl4j.service;

import lombok.extern.slf4j.Slf4j;
import org.deeplearning4j.datasets.iterator.utilty.ListDataSetIterator;
import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.layers.DenseLayer;
import org.deeplearning4j.nn.conf.layers.OutputLayer;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.weights.WeightInit;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.nd4j.evaluation.classification.Evaluation;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;
import org.springframework.stereotype.Service;

import java.util.*;

/**
 * 🌸 CLASIFICADOR DE IRIS - MULTICLASE
 * 
 * El dataset Iris es el "Hello World" del Machine Learning.
 * Contiene medidas de 150 flores de 3 especies:
 * - Setosa
 * - Versicolor
 * - Virginica
 * 
 * FEATURES (4 entradas):
 * 1. Longitud del sépalo (cm)
 * 2. Ancho del sépalo (cm)
 * 3. Longitud del pétalo (cm)
 * 4. Ancho del pétalo (cm)
 * 
 * CONCEPTOS NUEVOS:
 * - Clasificación multiclase (3 clases vs binario)
 * - Softmax activation (probabilidades que suman 1)
 * - Cross-entropy loss
 * - One-hot encoding
 * - Train/Test split
 * - Métricas: Accuracy, Precision, Recall, F1
 */
@Slf4j
@Service
public class IrisClassifierService {

    private MultiLayerNetwork model;
    private boolean isTrained = false;
    
    // Nombres de las especies
    private static final String[] SPECIES = {"Setosa", "Versicolor", "Virginica"};
    
    // Dataset completo de Iris (simplificado para la demo)
    // En producción usarías DataVec para cargar desde archivo
    private static final double[][] IRIS_DATA = {
        // Setosa (clase 0)
        {5.1, 3.5, 1.4, 0.2}, {4.9, 3.0, 1.4, 0.2}, {4.7, 3.2, 1.3, 0.2},
        {4.6, 3.1, 1.5, 0.2}, {5.0, 3.6, 1.4, 0.2}, {5.4, 3.9, 1.7, 0.4},
        {4.6, 3.4, 1.4, 0.3}, {5.0, 3.4, 1.5, 0.2}, {4.4, 2.9, 1.4, 0.2},
        {4.9, 3.1, 1.5, 0.1}, {5.4, 3.7, 1.5, 0.2}, {4.8, 3.4, 1.6, 0.2},
        {4.8, 3.0, 1.4, 0.1}, {4.3, 3.0, 1.1, 0.1}, {5.8, 4.0, 1.2, 0.2},
        {5.7, 4.4, 1.5, 0.4}, {5.4, 3.9, 1.3, 0.4}, {5.1, 3.5, 1.4, 0.3},
        {5.7, 3.8, 1.7, 0.3}, {5.1, 3.8, 1.5, 0.3},
        // Versicolor (clase 1)
        {7.0, 3.2, 4.7, 1.4}, {6.4, 3.2, 4.5, 1.5}, {6.9, 3.1, 4.9, 1.5},
        {5.5, 2.3, 4.0, 1.3}, {6.5, 2.8, 4.6, 1.5}, {5.7, 2.8, 4.5, 1.3},
        {6.3, 3.3, 4.7, 1.6}, {4.9, 2.4, 3.3, 1.0}, {6.6, 2.9, 4.6, 1.3},
        {5.2, 2.7, 3.9, 1.4}, {5.0, 2.0, 3.5, 1.0}, {5.9, 3.0, 4.2, 1.5},
        {6.0, 2.2, 4.0, 1.0}, {6.1, 2.9, 4.7, 1.4}, {5.6, 2.9, 3.6, 1.3},
        {6.7, 3.1, 4.4, 1.4}, {5.6, 3.0, 4.5, 1.5}, {5.8, 2.7, 4.1, 1.0},
        {6.2, 2.2, 4.5, 1.5}, {5.6, 2.5, 3.9, 1.1},
        // Virginica (clase 2)
        {6.3, 3.3, 6.0, 2.5}, {5.8, 2.7, 5.1, 1.9}, {7.1, 3.0, 5.9, 2.1},
        {6.3, 2.9, 5.6, 1.8}, {6.5, 3.0, 5.8, 2.2}, {7.6, 3.0, 6.6, 2.1},
        {4.9, 2.5, 4.5, 1.7}, {7.3, 2.9, 6.3, 1.8}, {6.7, 2.5, 5.8, 1.8},
        {7.2, 3.6, 6.1, 2.5}, {6.5, 3.2, 5.1, 2.0}, {6.4, 2.7, 5.3, 1.9},
        {6.8, 3.0, 5.5, 2.1}, {5.7, 2.5, 5.0, 2.0}, {5.8, 2.8, 5.1, 2.4},
        {6.4, 3.2, 5.3, 2.3}, {6.5, 3.0, 5.5, 1.8}, {7.7, 3.8, 6.7, 2.2},
        {7.7, 2.6, 6.9, 2.3}, {6.0, 2.2, 5.0, 1.5}
    };
    
    private static final int[] IRIS_LABELS = {
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,  // Setosa
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,  // Versicolor
        2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2   // Virginica
    };

    /**
     * Construye el clasificador de Iris.
     * 
     * ARQUITECTURA:
     * Input(4) -> Dense(10, ReLU) -> Dense(10, ReLU) -> Output(3, Softmax)
     * 
     * NUEVOS CONCEPTOS:
     * - ADAM optimizer: Más sofisticado que SGD, adapta learning rate
     * - SOFTMAX: Convierte salidas a probabilidades que suman 1
     * - MCXENT: Multi-Class Cross Entropy Loss
     */
    public Map<String, Object> buildNetwork(double learningRate) {
        log.info("🔧 Construyendo clasificador de Iris...");

        MultiLayerConfiguration conf = new NeuralNetConfiguration.Builder()
            .seed(42)
            .weightInit(WeightInit.XAVIER)
            // ADAM: Adaptive Moment Estimation
            // Combina momentum + learning rate adaptativo
            // Generalmente funciona mejor que SGD "out of the box"
            .updater(new Adam(learningRate))
            .list()
            // Primera capa oculta
            .layer(0, new DenseLayer.Builder()
                .nIn(4)           // 4 features de entrada
                .nOut(10)         // 10 neuronas
                .activation(Activation.RELU)
                .build())
            // Segunda capa oculta (más profundidad = más capacidad)
            .layer(1, new DenseLayer.Builder()
                .nIn(10)
                .nOut(10)
                .activation(Activation.RELU)
                .build())
            // Capa de salida con SOFTMAX
            .layer(2, new OutputLayer.Builder(LossFunctions.LossFunction.MCXENT)
                .nIn(10)
                .nOut(3)          // 3 clases de flores
                .activation(Activation.SOFTMAX)  // ¡Importante!
                .build())
            .build();

        model = new MultiLayerNetwork(conf);
        model.init();
        model.setListeners(new ScoreIterationListener(50));

        Map<String, Object> result = new HashMap<>();
        result.put("architecture", "Input(4) -> Dense(10, ReLU) -> Dense(10, ReLU) -> Output(3, Softmax)");
        result.put("totalParameters", model.numParams());
        result.put("optimizer", "Adam");
        result.put("lossFunction", "Multi-Class Cross Entropy");
        result.put("explanation", getSoftmaxExplanation());
        
        return result;
    }

    /**
     * Entrena el clasificador con el dataset de Iris.
     */
    public Map<String, Object> train(int epochs) {
        if (model == null) {
            buildNetwork(0.01);
        }

        // Preparar datos
        List<DataSet> allData = prepareData();
        
        // Shuffle y split train/test (80/20)
        Collections.shuffle(allData, new Random(42));
        int splitIdx = (int) (allData.size() * 0.8);
        
        List<DataSet> trainData = allData.subList(0, splitIdx);
        List<DataSet> testData = allData.subList(splitIdx, allData.size());

        DataSetIterator trainIterator = new ListDataSetIterator<>(trainData, trainData.size());
        
        log.info("🏋️ Entrenando con {} muestras, testeando con {}...", 
                trainData.size(), testData.size());

        // Entrenar
        for (int i = 0; i < epochs; i++) {
            trainIterator.reset();
            model.fit(trainIterator);
            
            if (i % 100 == 0) {
                log.debug("Época {}: Score = {}", i, model.score());
            }
        }

        isTrained = true;

        // Evaluar en test set
        DataSetIterator testIterator = new ListDataSetIterator<>(testData, testData.size());
        Evaluation eval = model.evaluate(testIterator);

        Map<String, Object> result = new HashMap<>();
        result.put("epochs", epochs);
        result.put("trainSamples", trainData.size());
        result.put("testSamples", testData.size());
        result.put("accuracy", eval.accuracy());
        result.put("precision", eval.precision());
        result.put("recall", eval.recall());
        result.put("f1Score", eval.f1());
        result.put("confusionMatrix", eval.confusionMatrix().toString());
        result.put("explanation", getMetricsExplanation(eval));
        
        log.info("✅ Entrenamiento completado. Accuracy: {:.2f}%", eval.accuracy() * 100);
        return result;
    }

    /**
     * Clasifica una nueva flor.
     */
    public Map<String, Object> classify(double sepalLength, double sepalWidth, 
                                        double petalLength, double petalWidth) {
        if (!isTrained) {
            throw new IllegalStateException("El modelo no ha sido entrenado");
        }

        INDArray input = Nd4j.create(new double[] {
            sepalLength, sepalWidth, petalLength, petalWidth
        }).reshape(1, 4);

        INDArray output = model.output(input);
        
        // Encontrar la clase con mayor probabilidad
        int predictedClass = Nd4j.argMax(output, 1).getInt(0);
        
        Map<String, Object> result = new HashMap<>();
        result.put("input", Map.of(
            "sepalLength", sepalLength,
            "sepalWidth", sepalWidth,
            "petalLength", petalLength,
            "petalWidth", petalWidth
        ));
        result.put("predictedSpecies", SPECIES[predictedClass]);
        result.put("probabilities", Map.of(
            "Setosa", String.format("%.2f%%", output.getDouble(0) * 100),
            "Versicolor", String.format("%.2f%%", output.getDouble(1) * 100),
            "Virginica", String.format("%.2f%%", output.getDouble(2) * 100)
        ));
        result.put("confidence", output.getDouble(predictedClass));
        result.put("explanation", getPredictionExplanation(output, predictedClass));
        
        return result;
    }

    /**
     * Prepara el dataset convirtiendo a formato DL4J.
     */
    private List<DataSet> prepareData() {
        List<DataSet> dataSets = new ArrayList<>();
        
        for (int i = 0; i < IRIS_DATA.length; i++) {
            INDArray features = Nd4j.create(IRIS_DATA[i]).reshape(1, 4);
            
            // One-hot encoding: [1,0,0] para Setosa, [0,1,0] para Versicolor, etc.
            INDArray label = Nd4j.zeros(1, 3);
            label.putScalar(0, IRIS_LABELS[i], 1.0);
            
            dataSets.add(new DataSet(features, label));
        }
        
        return dataSets;
    }

    private String getSoftmaxExplanation() {
        return """
            📊 SOFTMAX Y CLASIFICACIÓN MULTICLASE:
            
            SOFTMAX convierte un vector de números en probabilidades:
            
            softmax(xi) = e^xi / Σ(e^xj)
            
            Ejemplo: Si la red produce [2.0, 1.0, 0.5] para las 3 clases:
            - e^2.0 = 7.39
            - e^1.0 = 2.72
            - e^0.5 = 1.65
            - Suma = 11.76
            
            Probabilidades: [0.63, 0.23, 0.14] = 63% Setosa, 23% Versicolor, 14% Virginica
            
            CROSS-ENTROPY LOSS mide qué tan "sorprendido" está el modelo:
            Loss = -Σ(yi * log(pi))
            
            Si la etiqueta real es Setosa [1,0,0] y predecimos [0.9, 0.05, 0.05]:
            Loss = -(1*log(0.9) + 0*log(0.05) + 0*log(0.05)) = 0.105 (bajo, bueno!)
            
            Si predecimos [0.3, 0.4, 0.3]:
            Loss = -(1*log(0.3)) = 1.2 (alto, malo!)
            """;
    }

    private String getMetricsExplanation(Evaluation eval) {
        return String.format("""
            📈 EXPLICACIÓN DE MÉTRICAS:
            
            ACCURACY (%.2f%%): Porcentaje de predicciones correctas
            - Fácil de entender pero puede engañar con clases desbalanceadas
            
            PRECISION (%.2f%%): De las predicciones positivas, ¿cuántas son correctas?
            - "Cuando digo que es Setosa, ¿realmente lo es?"
            
            RECALL (%.2f%%): De los casos reales, ¿cuántos detecté?
            - "De todas las Setosa reales, ¿cuántas identifiqué?"
            
            F1-SCORE (%.2f%%): Media armónica de Precision y Recall
            - Útil cuando quieres un balance entre ambos
            
            MATRIZ DE CONFUSIÓN:
            - Filas: Clase real
            - Columnas: Clase predicha
            - Diagonal: Predicciones correctas
            - Fuera de diagonal: Errores
            """, 
            eval.accuracy() * 100, 
            eval.precision() * 100, 
            eval.recall() * 100, 
            eval.f1() * 100);
    }

    private String getPredictionExplanation(INDArray output, int predicted) {
        return String.format("""
            🔍 CÓMO FUNCIONA LA PREDICCIÓN:
            
            1. Tus 4 medidas pasan por las 2 capas ocultas
            2. Cada neurona extrae "características" (ej: "pétalos largos")
            3. La capa de salida combina todo en 3 scores
            4. SOFTMAX convierte scores en probabilidades
            5. Elegimos la clase con mayor probabilidad: %s
            
            La confianza (%.1f%%) indica qué tan "seguro" está el modelo.
            Mayor diferencia entre probabilidades = más confianza.
            """, 
            SPECIES[predicted], 
            output.getDouble(predicted) * 100);
    }

    public boolean isTrained() {
        return isTrained;
    }
}
