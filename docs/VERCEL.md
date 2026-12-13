# Vercel: preparado, sin publicar

El frontend se publica como archivos estáticos. Entrenamiento, inferencia y
backtest siguen ejecutándose localmente; Vercel solo recibe la web y los JSON
validados. No necesita Docker, FastAPI ni un modelo PKL/ONNX en el servidor.

## Preparar ahora (solo local)

Desde la raíz del repo, con una release ya preparada y activada:

```bash
.venv/bin/python src/publication/build_vercel.py
```

También se puede usar `uv run python src/publication/build_vercel.py`.
El comando usa solo la biblioteca estándar y no instala paquetes ni accede a
Internet. `--data-dir <ruta>` permite elegir otro directorio de releases.

Genera `.vercel/output/config.json` y `.vercel/output/static/`, siguiendo la
[Build Output API de Vercel](https://vercel.com/docs/build-output-api).
No requiere cuenta ni CLI de Vercel y no publica nada.

- Copia una lista explícita de HTML, CSS, JS y cuatro SVG.
- Captura `current.json` una sola vez y valida cada release preparada.
- Incluye las cuatro piezas JSON de cada versión válida, conservando las
  anteriores para visitas abiertas y rollback. Ignora archivos adicionales.
- Excluye modelos, parquet, logs, código Python y archivos privados del repo.
- Rechaza datos inconsistentes antes de reemplazar el paquete anterior.
- Regenerar reemplaza solo `output/`; no cambia la activación local ni los
  datos originales. Nunca editar el resultado a mano.

Para revisar el resultado localmente:

```bash
.venv/bin/python -m http.server 8081 --bind 127.0.0.1 --directory .vercel/output/static
```

Abrir <http://127.0.0.1:8081>; detener con Ctrl+C. Este servidor permite revisar
el contenido, pero no interpreta las reglas de caché de Vercel.

Los JSON y el resultado generado están ignorados por Git: un clon nuevo necesita
recuperar o generar las releases antes de preparar el paquete.
`.vercel/README.md` documenta los directorios generados y los metadatos locales.

## Caché y latencia

`web/vercel-output.json` define las reglas que el constructor copia al paquete:

| Recurso | Cache-Control |
| --- | --- |
| `data/current.json` | `no-store` |
| JSON de versiones existentes | `public, max-age=31536000, immutable` |
| HTML, JS, CSS y SVG | `public, max-age=0, must-revalidate` |
| Rutas inexistentes | `no-store`, HTTP 404 |

La web sirve recursos locales y calcula montos/gráficos en el navegador.
No hay funciones que arrancar ni cálculos del modelo durante una visita.
Las rutas inexistentes no se redirigen al HTML; un JSON faltante sigue siendo
un error explícito. Las reglas siguen la
[configuración de Build Output](https://vercel.com/docs/build-output-api/configuration).

## Publicar más adelante (NO ejecutado)

Este paso crea un sitio accesible por red, incluso si se llama "preview".
No está incluido en la preparación actual.

1. Tener cuenta de Vercel y su CLI instalada. Desde la raíz del repo, ejecutar
   `vercel login` y `vercel link`; elegir el proyecto y framework **Other**.
   No importar el repositorio para generar builds automáticos.
2. Regenerar y revisar el paquete local con el comando anterior. No ejecutar
   `vercel build`: los datos locales ignorados por Git ya están empaquetados.
3. Cuando se decida publicar, ejecutar `vercel deploy --prebuilt` para una URL
   de revisión. Ese comando ya crea un deployment; no es una prueba local.
4. Revisar la URL y, cuando corresponda publicar en producción, usar
   `vercel deploy --prebuilt --prod` desde la misma raíz.

El [modo prebuilt](https://vercel.com/docs/cli/deploy#prebuilt) sube el resultado
preparado en `.vercel/output`; el flujo no sube el repo como código de una API.
No ejecutar un deploy sin `--prebuilt`. No se requieren secretos del modelo.
`vercel.json` establece `git.deploymentEnabled: false` para
[deshabilitar los despliegues por push](https://vercel.com/docs/project-configuration/git-configuration).
Hacer commit/push no ejecuta los comandos manuales anteriores.

La selección local queda congelada dentro del paquete: activar otra release
local no cambia un sitio publicado. Cada actualización requiere volver a
preparar y publicar. Para rollback, activar un ID anterior, reconstruir y
publicar de nuevo; también se puede restaurar un deployment anterior en Vercel.

## Comprobaciones pendientes hasta publicar

No se creó ni vinculó un proyecto Vercel en esta etapa. HTTPS, acceso IPv4,
cabeceras efectivas del CDN y latencia pública requieren una URL desplegada.
Cuando exista, comprobar desde una terminal:

```bash
# Reemplazar por la URL real antes de ejecutar:
URL=https://tu-proyecto.vercel.app
curl -4 -I "$URL/"
curl -4 -I "$URL/data/current.json"
curl -4 -I "$URL/data/releases/20261208T214309_8f141109/prediction.json"
curl -4 -I "$URL/no-existe.json"
curl -4 -s -o /dev/null -w 'TTFB=%{time_starttransfer}s total=%{time_total}s\n' "$URL/"
```

Usar el ID efectivamente publicado. Revisar las dos pestañas en escritorio y
móvil. Medir además la primera carga con caché desactivada en Network del
navegador y repetir con caché activada; el tiempo del HTML por sí solo no mide
la carga de los JSON ni el render del gráfico. No se promete una latencia
pública hasta medirla.
