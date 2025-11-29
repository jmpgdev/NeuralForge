package com.demo.dl4j;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

/**
 * Aplicación de demostración de Deeplearning4J con Spring Boot.
 * 
 * Esta PoC incluye:
 * - Red neuronal para clasificación de patrones XOR (entender backpropagation)
 * - Clasificador de iris (ejemplo clásico de ML)
 * - Predictor de secuencias numéricas (LSTM básico)
 */
@SpringBootApplication
public class Dl4jDemoApplication {

    public static void main(String[] args) {
        SpringApplication.run(Dl4jDemoApplication.class, args);
    }
}
