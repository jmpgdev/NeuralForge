package com.demo.dl4j.controller;

import com.demo.dl4j.service.XorNetworkService;
import lombok.RequiredArgsConstructor;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.Map;

/**
 * 🎮 CONTROLADOR XOR
 * 
 * Endpoints para experimentar con la red neuronal XOR.
 * Ideal para entender los fundamentos del deep learning.
 */
@RestController
@RequestMapping("/api/xor")
@RequiredArgsConstructor
public class XorController {

    private final XorNetworkService xorService;

    /**
     * GET /api/xor/info
     * Información general sobre el problema XOR y por qué es importante.
     */
    @GetMapping("/info")
    public ResponseEntity<Map<String, Object>> getInfo() {
        return ResponseEntity.ok(Map.of(
            "title", "Problema XOR - El Hello World del Deep Learning",
            "description", """
                XOR (OR exclusivo) es fundamental porque:
                1. NO puede resolverse con un perceptrón simple (1 capa)
                2. Requiere al menos 1 capa oculta
                3. Demuestra el poder de la no-linealidad
                """,
            "truthTable", Map.of(
                "0 XOR 0", 0,
                "0 XOR 1", 1,
                "1 XOR 0", 1,
                "1 XOR 1", 0
            ),
            "endpoints", Map.of(
                "build", "POST /api/xor/build?learningRate=0.1",
                "train", "POST /api/xor/train?epochs=1000",
                "predict", "GET /api/xor/predict?x1=0&x2=1",
                "weights", "GET /api/xor/weights"
            )
        ));
    }

    /**
     * POST /api/xor/build
     * Construye la arquitectura de la red.
     * 
     * @param learningRate Tasa de aprendizaje (default 0.1)
     */
    @PostMapping("/build")
    public ResponseEntity<Map<String, Object>> buildNetwork(
            @RequestParam(defaultValue = "0.1") double learningRate) {
        return ResponseEntity.ok(xorService.buildNetwork(learningRate));
    }

    /**
     * POST /api/xor/train
     * Entrena la red con los datos XOR.
     * 
     * @param epochs Número de épocas de entrenamiento (default 1000)
     */
    @PostMapping("/train")
    public ResponseEntity<Map<String, Object>> train(
            @RequestParam(defaultValue = "1000") int epochs) {
        return ResponseEntity.ok(xorService.train(epochs));
    }

    /**
     * GET /api/xor/predict
     * Realiza una predicción XOR.
     * 
     * @param x1 Primer bit (0 o 1)
     * @param x2 Segundo bit (0 o 1)
     */
    @GetMapping("/predict")
    public ResponseEntity<Map<String, Object>> predict(
            @RequestParam double x1,
            @RequestParam double x2) {
        return ResponseEntity.ok(xorService.predict(x1, x2));
    }

    /**
     * GET /api/xor/weights
     * Inspecciona los pesos de la red (para entender qué aprendió).
     */
    @GetMapping("/weights")
    public ResponseEntity<Map<String, Object>> getWeights() {
        return ResponseEntity.ok(xorService.inspectWeights());
    }

    /**
     * GET /api/xor/status
     * Estado actual del modelo.
     */
    @GetMapping("/status")
    public ResponseEntity<Map<String, Object>> getStatus() {
        return ResponseEntity.ok(Map.of(
            "trained", xorService.isTrained(),
            "ready", xorService.isTrained()
        ));
    }
}
