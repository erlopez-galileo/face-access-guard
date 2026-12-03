# Resultados de Evaluación — dataset_eval

## Barrido de umbral (`THRESHOLD_L2`)

| Umbral L2 | Muestras | TP | FP | TN | FN | Accuracy | Precision | Recall | F1 | FAR | FRR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.55 | 751 | 3 | 0 | 747 | 1 | 0.999 | 1.000 | 0.750 | 0.857 | 0.000 | 0.250 |
| 0.65 | 751 | 4 | 0 | 747 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| 0.75 | 751 | 4 | 0 | 747 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| 0.85 | 751 | 4 | 0 | 747 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| 0.95 | 751 | 4 | 0 | 747 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| 1.05 | 751 | 4 | 0 | 747 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| 1.15 | 751 | 4 | 15 | 732 | 0 | 0.980 | 0.211 | 1.000 | 0.348 | 0.020 | 0.000 |
| 1.25 | 751 | 4 | 55 | 692 | 0 | 0.927 | 0.068 | 1.000 | 0.127 | 0.074 | 0.000 |

## Latencia de inferencia (MTCNN + InceptionResnetV1)

- Imágenes procesadas: **758**
- Latencia media por frame analizado: **62.4 ms**
- Percentil 95 (p95): **66.1 ms**

| `PROCESS_EVERY_N_FRAMES` | Tiempo medio efectivo / frame de video | FPS teóricos máx. (límite CPU/GPU) |
|---:|---:|---:|
| 1 | 62.4 ms | 16.0 FPS |
| 3 | 20.8 ms | 48.1 FPS |
| 5 | 12.5 ms | 80.1 FPS |
