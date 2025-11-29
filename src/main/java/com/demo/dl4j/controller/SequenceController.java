package com.demo.dl4j.controller;

import com.demo.dl4j.service.SequencePredictorService;
import lombok.RequiredArgsConstructor;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.Arrays;
import java.util.Map;

/**
 * 🔄 CONTROLADOR LSTM / SECUENCIAS
 * 
 * Endpoints para experimentar con redes recurrentes LSTM.
 * Aprenderás sobre memoria, secuencias y predicción temporal.
 */
@RestController
@RequestMapping("/api/sequence")
@RequiredArgsConstructor
public class SequenceController {

    private final SequencePredictorService sequenceService;

    /**
     * GET /api/sequence/info
     * Información sobre LSTM y predicción de secuencias.
     */
    @GetMapping("/info")
    public ResponseEntity<Map<String, Object>> getInfo() {
        return ResponseEntity.ok(Map.of(
            "title", "LSTM - Predicción de Secuencias",
            "description", """
                LSTM (Long Short-Term Memory) es una arquitectura de red neuronal
                diseñada para aprender dependencias a largo plazo en secuencias.
                """,
            "useCases", new String[] {
                "Series temporales (precios, temperatura, etc.)",
                "Procesamiento de lenguaje natural",
                "Reconocimiento de voz",
                "Generación de música",
                "Detección de anomalías"
            },
            "keyComponents", Map.of(
                "forgetGate", "Decide qué información olvidar",
                "inputGate", "Decide qué nueva información guardar",
                "outputGate", "Decide qué mostrar como salida",
                "cellState", "La 'memoria' que se transporta a través del tiempo"
            ),
            "endpoints", Map.of(
                "build", "POST /api/sequence/build?hiddenUnits=50&learningRate=0.01",
                "trainSine", "POST /api/sequence/train/sine?epochs=100&sequenceLength=20",
                "trainCustom", "POST /api/sequence/train/custom",
                "predict", "POST /api/sequence/predict",
                "predictMultiple", "POST /api/sequence/predict/multiple?stepsAhead=10"
            )
        ));
    }

    /**
     * POST /api/sequence/build
     * Construye la arquitectura LSTM.
     */
    @PostMapping("/build")
    public ResponseEntity<Map<String, Object>> buildNetwork(
            @RequestParam(defaultValue = "50") int hiddenUnits,
            @RequestParam(defaultValue = "0.01") double learningRate) {
        return ResponseEntity.ok(sequenceService.buildNetwork(hiddenUnits, learningRate));
    }

    /**
     * POST /api/sequence/train/sine
     * Entrena con una función sinusoidal (demo de patrones periódicos).
     */
    @PostMapping("/train/sine")
    public ResponseEntity<Map<String, Object>> trainOnSine(
            @RequestParam(defaultValue = "100") int epochs,
            @RequestParam(defaultValue = "20") int sequenceLength) {
        return ResponseEntity.ok(sequenceService.trainOnSineWave(epochs, sequenceLength));
    }

    /**
     * POST /api/sequence/train/custom
     * Entrena con una secuencia personalizada.
     * 
     * Body JSON:
     * {
     *   "sequence": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
     *   "epochs": 200,
     *   "lookback": 5
     * }
     */
    @PostMapping("/train/custom")
    public ResponseEntity<Map<String, Object>> trainOnCustom(
            @RequestBody Map<String, Object> request) {
        
        @SuppressWarnings("unchecked")
        java.util.List<Number> seqList = (java.util.List<Number>) request.get("sequence");
        double[] sequence = seqList.stream()
            .mapToDouble(Number::doubleValue)
            .toArray();
        
        int epochs = request.containsKey("epochs") 
            ? ((Number) request.get("epochs")).intValue() 
            : 200;
        int lookback = request.containsKey("lookback") 
            ? ((Number) request.get("lookback")).intValue() 
            : 5;
        
        return ResponseEntity.ok(sequenceService.trainOnCustomSequence(sequence, epochs, lookback));
    }

    /**
     * POST /api/sequence/predict
     * Predice el siguiente valor dada una secuencia.
     * 
     * Body JSON:
     * {
     *   "sequence": [0.1, 0.2, 0.3, 0.4, 0.5]
     * }
     */
    @PostMapping("/predict")
    public ResponseEntity<Map<String, Object>> predict(
            @RequestBody Map<String, Object> request) {
        
        @SuppressWarnings("unchecked")
        java.util.List<Number> seqList = (java.util.List<Number>) request.get("sequence");
        double[] sequence = seqList.stream()
            .mapToDouble(Number::doubleValue)
            .toArray();
        
        return ResponseEntity.ok(sequenceService.predict(sequence));
    }

    /**
     * POST /api/sequence/predict/multiple
     * Predice múltiples pasos hacia adelante.
     * 
     * Body JSON:
     * {
     *   "sequence": [0.1, 0.2, 0.3, 0.4, 0.5]
     * }
     */
    @PostMapping("/predict/multiple")
    public ResponseEntity<Map<String, Object>> predictMultiple(
            @RequestBody Map<String, Object> request,
            @RequestParam(defaultValue = "10") int stepsAhead) {
        
        @SuppressWarnings("unchecked")
        java.util.List<Number> seqList = (java.util.List<Number>) request.get("sequence");
        double[] sequence = seqList.stream()
            .mapToDouble(Number::doubleValue)
            .toArray();
        
        return ResponseEntity.ok(sequenceService.predictMultiple(sequence, stepsAhead));
    }

    /**
     * GET /api/sequence/demo-sequences
     * Secuencias de ejemplo para probar.
     */
    @GetMapping("/demo-sequences")
    public ResponseEntity<Map<String, Object>> getDemoSequences() {
        return ResponseEntity.ok(Map.of(
            "fibonacci", Map.of(
                "sequence", new int[] {1, 1, 2, 3, 5, 8, 13, 21, 34, 55},
                "tip", "Secuencia donde cada número es la suma de los dos anteriores"
            ),
            "arithmetic", Map.of(
                "sequence", new int[] {2, 4, 6, 8, 10, 12, 14, 16, 18, 20},
                "tip", "Secuencia aritmética simple (incremento de 2)"
            ),
            "geometric", Map.of(
                "sequence", new double[] {1, 2, 4, 8, 16, 32, 64, 128},
                "tip", "Secuencia geométrica (cada término es el doble del anterior)"
            ),
            "sineWave", Map.of(
                "description", "Usa el endpoint /train/sine para entrenar con función seno",
                "tip", "Perfecto para aprender patrones periódicos"
            )
        ));
    }

    /**
     * GET /api/sequence/status
     */
    @GetMapping("/status")
    public ResponseEntity<Map<String, Object>> getStatus() {
        return ResponseEntity.ok(Map.of(
            "trained", sequenceService.isTrained(),
            "ready", sequenceService.isTrained()
        ));
    }
}
