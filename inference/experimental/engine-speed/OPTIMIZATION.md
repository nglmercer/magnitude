# Propuesta de optimización para hacer usable Magnitude

Fecha: 2026-12-09. Esta propuesta usa las mediciones de
`evidence/engine-speed-benchmark.json` y una prueba adicional sin cache de
kernels.

## CPU, CUDA y Vulkan

Todas las mediciones anteriores se hicieron **solo en CPU**.

La máquina tiene una NVIDIA T4, pero el driver NVIDIA no está instalado:
`nvidia-smi` no existe y no hay dispositivos `/dev/nvidia*`. Por tanto CUDA no
se puede medir en esta sesión todavía. Vulkan sí existe en el sistema, pero el
único dispositivo visible es `llvmpipe`, una implementación Vulkan sobre CPU;
no es aceleración GPU real. El ICD virtio/Vulkan falla al crear instancia.

Magnitude sí está diseñado para seleccionar backends con:

```text
--device auto|metal|cuda|vulkan|cpu|SELECTOR
```

y en Linux el árbol compila/descubre backends CUDA y Vulkan. El bloqueo actual
no es la interfaz del engine: es el driver NVIDIA ausente y la falta de
validación/medición real de esos backends para este modelo.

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
   - Implementar correctamente `rope_freqs.weight` o leer/exportar scaling
     metadata en GGUF.
   - Convertir el soporte experimental de tied embeddings en camino admitido y
     validado.
   - Motivo: el benchmark fue correcto en posiciones cortas, pero el rope actual
     no es production-complete.

3. **Medir prefill como métrica de primera clase.**
   - Añadir prompts de 32/128/512/2048 tokens al harness.
   - Reportar `prompt_per_second`, `time_to_first_token` y decode por separado.
   - Motivo: optimizar solo tok/s de decode oculta el problema real de TTFT.

### P1 — CPU: cerrar la brecha de prefill

4. **Añadir kernels AVX-512 VNNI para quant dot/GEMM.**
   - Esta CPU expone `avx512_vnni`; no se encontró uso explícito de VNNI en el
     árbol.
   - Objetivo: acelerar Q4_K/Q6_K en prefill y decode.
   - Validar contra llama.cpp/ggml, que sí usa caminos x86 optimizados.

5. **Crear/afinar kernels GEMM específicos de prefill.**
   - El decode actual es competitivo, pero prefill solo llega a ~99 tok/s frente
     a 178 tok/s de llama.cpp y 229 tok/s de Ollama.
   - Objetivo inicial: prefill >= 170 tok/s en prompts de ~70 tokens.
   - Revisar tiles 32/64/128/512 filas, packing de pesos y reutilización de
     cache L2/L3.

6. **Optimizar paralelismo CPU efectivo.**
   - Ya usa ~5.6 cores; estudiar sincronización, pinning y partición por columnas
     o bloques.
   - Medir 4/6/8 threads; no asumir que más threads siempre gana por bandwidth.

### P2 — decode y memoria

7. **Mantener decode como fortaleza, no como prioridad principal.**
   - Magnitude tuned ya está en 23.65 tok/s, ~6% sobre llama.cpp local.
   - Optimizaciones adicionales deben medirse contra regressions de prefill y RAM.

8. **Revisar layout de KV y attention.**
   - Especialmente para contextos largos y audio streaming.
   - Comparar dense vs `affine-k8v4` cuando el modelo lo admita.

### P3 — GPU real

9. **Validar CUDA en la T4 antes de más CPU microoptimización.**
   - CUDA debería beneficiar sobre todo prefill/prompt ingestion por paralelismo
     masivo; decode de modelos 1B puede seguir limitado por memoria/lanzamiento.
   - Instalar driver solo con aprobación del usuario.

10. **Vulkan como portabilidad, no como primera opción NVIDIA.**
    - En NVIDIA, CUDA es la ruta prioritaria.
    - Vulkan es útil para AMD/Intel/integradas o donde CUDA no exista.
    - `llvmpipe` no cuenta como GPU real y probablemente no superará al backend
      CPU nativo.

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
para CPU y tendría una base clara para evaluar CUDA/Vulkan.
