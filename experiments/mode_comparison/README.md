# Model B: diagnóstico y optimización corregida

`run.py` ahora usa selección temporal sobre validaciones históricas, con varias
semillas. Reemplaza el runner que ordenaba candidatos usando métricas de test.
Los experimentos históricos se conservan; sus rankings no son evidencia de test
independiente. El antiguo `experiments/hpo/run.py` sigue siendo exploratorio.

## Corrida piloto (corta)

Desde la raíz del repo, con `.venv` ya instalada:

```bash
.venv/bin/python experiments/mode_comparison/run.py search --pilot --dry-run
.venv/bin/python experiments/mode_comparison/run.py search --pilot
# Reemplazar RUTA por el directorio impreso al terminar search:
.venv/bin/python experiments/mode_comparison/run.py evaluate RUTA
```

El piloto usa 2/4 episodios, dos semillas (7 y 42) y una referencia abreviada
de 4 episodios. Verifica el flujo; **no mide la calidad del modelo de producción
de 54.000 episodios ni justifica reemplazarlo**. No descarga datos ni modifica
el modelo, sus YAML operativos, las releases de la app o Vercel.

## Búsqueda larga (ejecución separada)

```bash
.venv/bin/python experiments/mode_comparison/run.py search --dry-run
.venv/bin/python experiments/mode_comparison/run.py search
.venv/bin/python experiments/mode_comparison/run.py evaluate RUTA
```

`src/config/model_b_search.yaml` define la grilla: 2.000/8.000 episodios,
aprendizaje 0,02/0,05, schedules constante/por visitas y decaimiento de
exploración 0,95/0,9995 (16 candidatos). Los demás
parámetros provienen del modelo seleccionado. Se prueban tres semillas
(7, 42 y 99), tanto para Q-learning como para el simulador. La búsqueda completa
puede llevar horas. La referencia final conserva los 54.000 episodios originales.

`--config RUTA` permite usar otra grilla; `--dataset RUTA` permite otro parquet.
Sin ese argumento, se toma el dataset del snapshot activo, igual que la app.
`--output-dir RUTA` permite reanudar una búsqueda: los datos y el protocolo deben
coincidir exactamente y se omiten las combinaciones ya guardadas. No se admiten
las antiguas opciones `--source-experiment`, `--episodes` o `--resume-dir`;
la grilla vive en YAML y la reanudación usa `--output-dir`.

## Protocolo

1. Reservar los últimos 24 meses antes de construir las ventanas de búsqueda.
2. Entrenar con ventanas de 48 meses y validar en los siguientes 12, avanzando
   12 meses. Se exigen al menos dos ventanas de validación sin solapamiento.
   Los meses de validación de una ventana pueden pasar a ser entrenamiento en
   otra posterior, como ocurriría al avanzar el tiempo.
3. Evaluar cada candidato en todas las ventanas y semillas, con política
   congelada y un simulador ajustado exclusivamente al entrenamiento permitido.
4. Elegir por **media del exceso de Sharpe neto frente a inversa volatilidad,
   menos su desviación estándar poblacional**, calculadas sobre ventanas y
   semillas. El benchmark y la política (`modal` por defecto) se fijan antes de
   la búsqueda. Desempates: menor turnover medio y luego menor ID de candidato.
   Es un criterio de estabilidad, no una prueba de significación estadística;
   no se tratan las semillas como nuevas observaciones de mercado.
5. Guardar `selection.json` sin evaluar test. El comando `evaluate` lee esa
   selección, reentrena ganador y referencia con los últimos 60 meses previos
   al test, y evalúa ambos con todas las semillas. No reordena por test.

El último test histórico **ya fue observado durante investigaciones previas**.
La separación del código evita usarlo en este nuevo ranking, pero no lo
convierte en un holdout intacto. Confirmar mejoras requerirá datos futuros y
estabilidad en más períodos. Incluso un score ganador negativo queda registrado;
no hay promoción automática ni garantía de superar baselines.

## Diagnósticos y archivos

Se generan bajo `analysis/hyperparameter_search/model_b_corrected_*/`:

- `protocol.json`: parámetros, semillas, simulador, fechas y SHA-256 del parquet.
- `validation.csv`: métricas por candidato, ventana, semilla y estrategia.
- `ranking.csv` y `selection.json`: selección solo por validación.
- `summary.md`: resumen de métricas medias entre semillas (no una curva
  combinada ni una estimación con observaciones de mercado independientes).
- `test.csv`: ganador y referencia en el período reservado; se rechaza una
  segunda evaluación sobre el mismo reporte completo.
- `models/` y `paths/`: Q-tables finales y trayectorias mensuales con acciones,
  pesos, retornos, costos y capital; cada carpeta generada tiene README.

Se comparan las políticas de **ejecución** y **objetivo modal publicado** usando
las mismas funciones de producción. El modal incluye el fallback al estado
aprendido más cercano; ejecución conserva su fallback existente a acción cero.
`fallback_months` cuenta esos casos según cada regla. Ninguna evaluación modifica
la Q-table. La cobertura se reporta sobre los 108 estados × 286 acciones.

Los cinco baselines conservan las convenciones del repo: referencias pasivas
sin costos; modelo y reglas con costo de 1,4% sobre turnover. Todas las curvas
cubren exactamente los mismos meses, incluida la primera decisión del período.
Se reportan exposición media por activo (cuando hay pesos), turnover, meses con
rebalanceo, retorno/Sharpe bruto y neto, drawdown y cobertura.

`cost_drag` es la diferencia entre capital bruto y neto compuesto **para las
mismas acciones**. No es una política reoptimizada sin costos.
`summed_cost_fraction` suma costos como fracción del capital mensual, no como
porcentaje de una inversión inicial constante. Los retornos, costos y pesos se
guardan como fracciones, no porcentajes. Sharpe usa tasa libre de riesgo cero.

Los resultados generados están ignorados por Git; el README de cada corrida
queda versionable. Los README de modelos/trayectorias se regeneran con sus datos.
Los checkpoints de validación se reemplazan mediante un archivo temporal.
Guardar un resultado de test nunca cambia la selección ni activa una release.
