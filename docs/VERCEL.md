# Vercel: sitio publicado y actualizaciones manuales

El frontend se publica como archivos estáticos. Entrenamiento, inferencia y
backtest siguen ejecutándose localmente; Vercel solo recibe la web y los JSON
validados. No necesita Docker, FastAPI ni un modelo PKL/ONNX en el servidor.

## Sitio publicado

- URL pública: <https://asset-allocation-rl.vercel.app>.
- Proyecto: `agpretini/asset-allocation-rl`, plan Hobby, preset **Other**.
- Release inicial: `20261219T161655_c55d7c5f` (`double_q_model_b`).
- Deployment inicial: `dpl_PLdWdyCWPNDRJcDjhxCxEsiZ47ab`, publicado el
  2026-12-19. Sin funciones ni builds del modelo en Vercel.
- Checkout vinculado localmente; los metadatos de `.vercel/` y archivos `.env*`
  están ignorados. No hay conexión Git ni despliegues automáticos por push.

HTTPS e IPv4 respondieron HTTP 200 sin sesión de Vercel. Se comprobaron las
cabeceras de caché de la tabla de abajo, HTTP 404 para recursos inexistentes y
archivos privados, y las dos pestañas en Chrome para escritorio/móvil sin
errores de JavaScript ni solicitudes fallidas. El dashboard quedó visible en
676 ms con caché desactivada y 253 ms en una carga repetida, en una medición
puntual desde esta máquina; no son garantías de latencia. El HTML por curl
IPv4 tuvo TTFB de 0,72 s.

## Credenciales locales (ignoradas por Git)

La sesión autenticada de la CLI está guardada en
`.vercel/credentials/auth.json`. El archivo contiene secretos de acceso;
no es la contraseña de la cuenta. Tiene permisos `600` y su directorio `700`.
Todo `.vercel/credentials/` está ignorado por Git y excluido del paquete web.
Este archivo solo existe en esta máquina; no se recupera al clonar el repo.

Para usar explícitamente esta sesión desde la raíz del repo:

```bash
vercel --global-config .vercel/credentials whoami
vercel --global-config .vercel/credentials deploy --prebuilt --prod --scope agpretini --project asset-allocation-rl
```

Si la sesión vence o se revoca, renovarla con:

```bash
vercel --global-config .vercel/credentials login
```

No pegar su contenido en documentación, commits ni mensajes. Las credenciales
locales y los metadatos del proyecto quedan fuera de los archivos públicos
que selecciona `build_vercel.py`.

## Preparar una actualización (solo local)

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

## Publicar una actualización

El sitio ya está en producción. Cada actualización sigue siendo manual y
publica un paquete local validado; incluso un deployment de revisión crea
una URL accesible por red.

1. Tener la CLI oficial instalada (`npm install -g vercel`, si se administra
   Node con npm). Desde un checkout nuevo, ejecutar `vercel login` y
   `vercel link --scope agpretini --project asset-allocation-rl --yes`. El
   checkout usado para el primer deployment ya está vinculado. El proyecto
   usa framework **Other**. No conectar Git para generar builds automáticos.
2. Regenerar y revisar el paquete local con el comando anterior. No ejecutar
   `vercel build`: los datos locales ignorados por Git ya están empaquetados.
3. Opcionalmente ejecutar `vercel deploy --prebuilt --scope agpretini
   --project asset-allocation-rl` para una URL de revisión. Ese comando ya
   crea un deployment; no es una prueba local.
4. Para actualizar el sitio público, ejecutar desde la raíz:

```bash
vercel deploy --prebuilt --prod --scope agpretini --project asset-allocation-rl
```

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

## Comprobar cada publicación

Repetir las comprobaciones públicas después de cada actualización:

```bash
URL=https://asset-allocation-rl.vercel.app
curl -4 -I "$URL/"
curl -4 -I "$URL/data/current.json"
curl -4 -I "$URL/data/releases/20261219T161655_c55d7c5f/prediction.json"
curl -4 -I "$URL/no-existe.json"
curl -4 -s -o /dev/null -w 'TTFB=%{time_starttransfer}s total=%{time_total}s\n' "$URL/"
```

Usar el ID efectivamente publicado. Revisar las dos pestañas en escritorio y
móvil. Medir además la primera carga con caché desactivada en Network del
navegador y repetir con caché activada; el tiempo del HTML por sí solo no mide
la carga de los JSON ni el render del gráfico. Registrar la medición y su
contexto; la latencia cambia con la conexión y la ubicación del visitante.
