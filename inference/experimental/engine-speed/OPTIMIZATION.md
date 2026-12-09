# Propuesta de optimización para hacer usable Magnitude

Fecha: 2026-12-09. Esta propuesta usa las mediciones de
`evidence/engine-speed-benchmark.json` y una prueba adicional sin cache de
kernels.

## CPU, CUDA y Vulkan

Las mediciones anteriores a esta sección se hicieron **solo en CPU**. Después se
instaló el driver NVIDIA de esta sesión y quedó activo:

- GPU: NVIDIA Tesla T4, 15 GiB;
- driver: 580.196.07, persistence mode activado;
- CUDA user-space: `cuInit=0` y un dispositivo visible;
- Vulkan real: `Tesla T4`, API 1.4.312, además de `llvmpipe` CPU.

Resultado importante: CUDA funciona a nivel driver, pero **el backend CUDA actual
de Magnitude no acepta la T4** porque es compute capability 7.5 y el emisor exige
mínimo sm_80. Vulkan sí abre la T4 y ejecuta el modelo.

Magnitude selecciona backends con:

```text
--device auto|metal|cuda|vulkan|cpu|SELECTOR
```

## Tercera ronda: Vulkan real en la T4

Evidencia nueva: `evidence/vulkan-t4-evidence.json`.

| Medición Llama 3.2 1B Q4_K_M | CPU Magnitude | Vulkan T4 Magnitude |
|---|---:|---:|
| Primera preparación fría | ~309 s | 520.71 s |
| Arranque con cache caliente | 11.40 s | 27.97 s |
| Decode nativo | 23.65 tok/s | ~149-170 tok/s |
| Prefill corto (~44 tokens) | ~99-181 tok/s según medición | ~131-181 tok/s |
| Prefill largo único | 155-196 tok/s | ~1226-1405 tok/s |
| TTFT streaming caliente | ~0.7 s | ~0.059-0.063 s |
| Memoria del dispositivo | RAM host | ~1.0 GiB VRAM |

Prefill Vulkan medido con prompts únicos después de calentar clases de shape:

| Tokens reales del prompt | Vulkan T4 |
|---:|---:|
| 221 | 1225.7 tok/s |
| 495 | 1399.0-1405.5 tok/s |
| 1612 | 1342.7-1353.0 tok/s |

Lectura:

- Vulkan cambia la conclusión de usabilidad: decode es **~6-7x** el backend CPU y
  prefill largo es **~6-9x** el backend CPU.
- La respuesta simple de control (“why the sky is blue”) fue semánticamente
  correcta, así que no es solo ejecución vacía.
- El costo frío es peor que CPU y el arranque caliente también es más lento; el
  problema de preparación/startup se vuelve aún más importante.
- CUDA no es la ruta disponible en esta T4 sin cambiar el backend/emitter: el
  límite sm_80 lo rechaza antes de compilar nada.
- Vulkan deja de ser “segunda opción teórica” y pasa a ser la ruta GPU práctica
  en esta máquina.

## Nueva evidencia: tuning sí importa para decode, no para prefill

| Configuración Magnitude | Startup | Decode nativo | Prompt nativo |
|---|---:|---:|---:|
| Sin cache, kernels por defecto | 9.38 s | 16.11 tok/s | 98.30 tok/s |
| Cache tuned ya caliente | 11.40 s | 23.65 tok/s | 99.08 tok/s |
| Primera preparación fría | ~309 s | - | - |

Lectura:

- El tuning mejora decode ~47% (`16.11 -> 23.65 tok/s`).
- El tuning **no** mejora el prefill (`98.3 -> 99.1 tok/s`).
- Por tanto el cuello de botella principal de usabilidad interactiva no es
  falta de tuning: es el camino de prefill/prompt ingestion.
- Durante generación se observó uso de CPU alrededor de 557% en una máquina de
  8 cores; no es un problema trivial de “un solo hilo”, aunque sí puede haber
  pérdida por sincronización/particionamiento.


## Segunda ronda experimental: prefill scaling y dos hipótesis revertidas

Evidencia nueva: `evidence/prefill-scaling-experiment.json`.

### Scaling de prefill en el mismo modelo GGUF

| Prompt aprox. | Magnitude 512 rows | Magnitude 1024 rows experimental | llama.cpp |
|---:|---:|---:|---:|
| 140 tokens | 128 tok/s | 118 tok/s | 202 tok/s |
| 365 tokens | 196 tok/s | 163 tok/s | 234 tok/s |
| 1279 tokens | 177 tok/s | 175 tok/s | 212 tok/s |
| 1888 tokens | 155 tok/s | 145 tok/s | 198 tok/s |

Lectura:

- El prefill de Magnitude mejora con prompts medianos, pero sigue por debajo de
  llama.cpp; la brecha es mayor en prompts cortos/interactivos.
- Los procesos usan ~7.2-7.3 cores en llama.cpp y ~6.9 cores en Magnitude durante
  prefill, así que la diferencia principal no es simplemente activar más hilos.
- La identidad de tuning detectada por Magnitude es `x86v4vnni`: la CPU sí se
  reconoce como AVX-512/VNNI. El trabajo restante es la calidad/integración de
  esos kernels, no descubrir la CPU.

### Hipótesis medida y revertida: subir prefill CPU a 1024 rows

Se admitió experimentalmente `MAX_CLASS_ROWS` en CPU y se ejecutó con
`--prefill-tokens 1024`. No mejoró el throughput: los prompts pequeños y muy
largos fueron iguales o peores que con 512 rows, y la primera preparación costó
~74.6 s. El cambio se revirtió.

Conclusión: el cap de 512 rows no es el cuello principal en esta CPU.

### Hipótesis medida y revertida: tunear clases cortas M=65..129

El tuning normal optimiza prefill de contexto completo; en esta carga eso cae en
chunks exactos de 512 rows, dejando las clases de prompts cortos con peso cero.
Se añadió experimentalmente un contexto de tuning de 128 tokens para obligar a
medir `M=65..129`.

El tuner sí encontró candidatos “qualified” en microbenchmarks, pero la medida de
servidor completo empeoró o no mejoró:

- prompt nativo medido: 718-859 ms para 74-75 tokens;
- decode nativo medido: 2931-3190 ms para 64 tokens;
- referencia anterior: ~716 ms de prompt y ~2663 ms de decode equivalentes.

El cambio se revirtió. El control final con rope exacta y sin ese cambio mostró
una dispersión parecida (prompt 663-853 ms, decode 2831-3131 ms), así que la
regresión no puede atribuirse solo al tuning; lo que sí queda demostrado es que
el tuning aislado **no produjo una mejora end-to-end**. Conclusión importante:
los microbenchmarks aislados de kernel no fueron predictivos del camino completo;
la optimización de prefill debe validarse end-to-end y probablemente atacar
packing/layout/scheduling, no solo elegir otro tile en una clase.

### Corrección conservada: rope real de Llama 3.2

Se implementó derivación de `rope_freqs.weight` para Llama 3.2 1B/3B reproduciendo
las operaciones f32 del conversor GGUF. El servidor ya carga y sirve el modelo con
los divisores validados en vez de ignorar el tensor. Esto es una corrección de
correctitud necesaria para usabilidad real; no se espera que cambie velocidad.

## Cambios propuestos, por prioridad

### P0 — usabilidad inmediata

1. **Separar preparación de kernels del arranque interactivo.**
   - Añadir/exponer un comando tipo `magnitude-prepare MODEL` para poblar el
     cache antes de servir.
   - En arranque sin cache, servir defaults inmediatamente (~9.4 s) y aplazar
     tuning a idle/background, o recargar/hot-swap cuando termine.
   - Motivo: 309 s de primera carga no es usable, pero 16 tok/s con defaults sí
     puede ser suficiente para empezar mientras se optimiza.

2. **Completar soporte real de Llama 3.2.**
   - Hecho en esta rama de forma experimental: `rope_freqs.weight` se deriva y
     valida para Llama 3.2 1B/3B.
   - Falta para producción: generalizar metadata de rope scaling y convertir el
     soporte experimental de tied embeddings en camino admitido y validado.

3. **Medir prefill como métrica de primera clase.**
   - Añadir prompts de 32/128/512/2048 tokens al harness.
   - Reportar `prompt_per_second`, `time_to_first_token` y decode por separado.
   - Motivo: optimizar solo tok/s de decode oculta el problema real de TTFT.

### P1 — CPU: cerrar la brecha de prefill

4. **Auditar y corregir los kernels AVX-512/VNNI existentes.**
   - La plataforma ya se detecta como `x86v4vnni`; no basta con “activar VNNI”.
   - Comparar codegen/camino Q4_K/Q6_K contra ggml/llama.cpp en GEMM corto.
   - Objetivo: explicar por qué con uso de CPU similar Magnitude queda ~20-40%
     por debajo en prefill largo y más en prompts cortos.

5. **Crear/afinar kernels GEMM específicos de prefill.**
   - El decode actual es competitivo, pero prefill solo llega a ~99 tok/s frente
     a 178 tok/s de llama.cpp y 229 tok/s de Ollama.
   - Objetivo inicial: prefill >= 170 tok/s en prompts de ~70 tokens.
   - Revisar tiles 32/64/128/512 filas, packing de pesos y reutilización de
     cache L2/L3.

6. **Optimizar paralelismo CPU efectivo.**
   - Decode usa ~5.6 cores; prefill largo usa ~6.9 cores. Estudiar sincronización,
     pinning y partición por columnas o bloques.
   - Medir 4/6/8 threads; no asumir que más threads siempre gana por bandwidth.

### P2 — decode y memoria

7. **Mantener decode como fortaleza, no como prioridad principal.**
   - Magnitude tuned ya está en 23.65 tok/s, ~6% sobre llama.cpp local.
   - Optimizaciones adicionales deben medirse contra regressions de prefill y RAM.

8. **Revisar layout de KV y attention.**
   - Especialmente para contextos largos y audio streaming.
   - Comparar dense vs `affine-k8v4` cuando el modelo lo admita.

### P3 — GPU real

9. **Usar Vulkan T4 como baseline GPU inmediato.**
   - Ya corre Llama 3.2 con ~149-170 tok/s decode y ~1.2-1.4k tok/s en prefill
     largo.
   - La siguiente comparación relevante no es CPU vs CUDA idealizada: es
     Magnitude Vulkan vs llama.cpp Vulkan/CUDA y contra el costo de preparación.

10. **Decidir si vale la pena soportar CUDA sm_75.**
    - La T4 es Turing/sm_75; el backend actual exige sm_80.
    - Opciones: bajar el emission floor si los kernels no requieren sm_80, o
      aceptar Vulkan como backend NVIDIA-Turing y reservar CUDA para Ampere+.
    - No conviene invertir en CUDA sm_75 sin antes comparar el Vulkan ya medido.

## Meta mínima para considerar Magnitude usable en CPU

Para el caso interactivo medido (~71 tokens de prompt, 64 tokens de salida):

- startup con cache: <= 10 s;
- primera carga sin preparación: <= 15 s y sin bloquear por tuning;
- prefill: >= 170 tok/s;
- decode: >= 23 tok/s;
- TTFT en prompt de 71 tokens: <= 0.45 s;
- total de 64 tokens: <= 3.1 s;
- RAM pico: <= 1.4 GiB para Llama 3.2 1B Q4_K_M.

Con esos números Magnitude quedaría al menos en el rango práctico de llama.cpp
para CPU. La medición Vulkan T4 ya supera con creces decode/TTFT/prefill, pero
todavía no resuelve el problema de preparación: 520 s frío y 28 s caliente son
el nuevo cuello de usabilidad.
