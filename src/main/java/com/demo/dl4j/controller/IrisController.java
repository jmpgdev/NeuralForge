package com.demo.dl4j.controller;

import com.demo.dl4j.service.IrisClassifierService;
import lombok.RequiredArgsConstructor;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.Map;

/**
 * 🌸 CONTROLADOR IRIS
 * 
 * Endpoints para el clasificador multiclase de flores Iris.
 * Aprenderás sobre Softmax, Cross-Entropy y métricas de clasificación.
 */
@RestController
@RequestMapping("/api/iris")
@RequiredArgsConstructor
public class IrisController {

    private final IrisClassifierService irisService;

    /**
     * GET /api/iris/info
     * Información sobre el dataset Iris y el clasificador.
     */
    @GetMapping("/info")
    public ResponseEntity<Map<String, Object>> getInfo() {
        return ResponseEntity.ok(Map.of(
            "title", "Clasificador de Iris - Clasificación Multiclase",
            "description", """
                El dataset Iris es el 'Hello World' del Machine Learning.
                Contiene medidas de 150 flores de 3 especies diferentes.
                """,
            "features", Map.of(
                "sepalLength", "Longitud del sépalo (cm)",
                "sepalWidth", "Ancho del sépalo (cm)",
                "petalLength", "Longitud del pétalo (cm)",
                "petalWidth", "Ancho del pétalo (cm)"
            ),
            "classes", new String[] {"Setosa", "Versicolor", "Virginica"},
            "concepts", new String[] {
                "Clasificación multiclase",
                "Softmax activation",
                "Cross-entropy loss",
                "One-hot encoding",
                "Train/Test split",
                "Métricas: Accuracy, Precision, Recall, F1"
            },
            "endpoints", Map.of(
                "build", "POST /api/iris/build?learningRate=0.01",
                "train", "POST /api/iris/train?epochs=500",
                "classify", "GET /api/iris/classify?sepalLength=5.1&sepalWidth=3.5&petalLength=1.4&petalWidth=0.2"
            )
        ));
    }

    /**
     * POST /api/iris/build
     * Construye la arquitectura del clasificador.
     */
    @PostMapping("/build")
    public ResponseEntity<Map<String, Object>> buildNetwork(
            @RequestParam(defaultValue = "0.01") double learningRate) {
        return ResponseEntity.ok(irisService.buildNetwork(learningRate));
    }

    /**
     * POST /api/iris/train
     * Entrena el clasificador con el dataset Iris.
     */
    @PostMapping("/train")
    public ResponseEntity<Map<String, Object>> train(
            @RequestParam(defaultValue = "500") int epochs) {
        return ResponseEntity.ok(irisService.train(epochs));
    }

    /**
     * GET /api/iris/classify
     * Clasifica una flor dadas sus medidas.
     */
    @GetMapping("/classify")
    public ResponseEntity<Map<String, Object>> classify(
            @RequestParam double sepalLength,
            @RequestParam double sepalWidth,
            @RequestParam double petalLength,
            @RequestParam double petalWidth) {
        return ResponseEntity.ok(irisService.classify(
            sepalLength, sepalWidth, petalLength, petalWidth));
    }

    /**
     * GET /api/iris/examples
     * Ejemplos típicos de cada especie para probar.
     */
    @GetMapping("/examples")
    public ResponseEntity<Map<String, Object>> getExamples() {
        return ResponseEntity.ok(Map.of(
            "setosa", Map.of(
                "sepalLength", 5.0,
                "sepalWidth", 3.4,
                "petalLength", 1.5,
                "petalWidth", 0.2,
                "tip", "Setosa tiene pétalos pequeños y sépalos anchos"
            ),
            "versicolor", Map.of(
                "sepalLength", 6.0,
                "sepalWidth", 2.9,
                "petalLength", 4.5,
                "petalWidth", 1.5,
                "tip", "Versicolor está en el medio en casi todas las medidas"
            ),
            "virginica", Map.of(
                "sepalLength", 6.5,
                "sepalWidth", 3.0,
                "petalLength", 5.5,
                "petalWidth", 2.0,
                "tip", "Virginica tiene los pétalos más grandes"
            )
        ));
    }

    /**
     * GET /api/iris/status
     */
    @GetMapping("/status")
    public ResponseEntity<Map<String, Object>> getStatus() {
        return ResponseEntity.ok(Map.of(
            "trained", irisService.isTrained(),
            "ready", irisService.isTrained()
        ));
    }
}
