import os
import time
import logging
import requests

# =====================================================
# MONITOREO Y REGISTRO DE EVENTOS (LOGS)
# =====================================================
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename="logs/novabot.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    encoding="utf-8"
)

# =====================================================
# BASE DE CONOCIMIENTO / REGLAS DEL AGENTE RETAIL
# =====================================================
RESPUESTAS_INTENCION = {
    "consultar_producto": (
        "Contamos con productos en las categorías de **Bebidas**, **Botanas** y **Lácteos**. "
        "Si subes una foto del artículo, puedo identificar su categoría automáticamente."
    ),
    "consultar_horario": (
        "Nuestro horario de atención en tienda física es de **lunes a domingo de 8:00 a 22:00 hrs**, "
        "y en tienda en línea estamos disponibles **24/7**."
    ),
    "estado_pedido": (
        "Para consultar el estatus de tu pedido, ten a la mano tu **número de orden** (ej. #NV-1024). "
        "Los pedidos locales se entregan el mismo día."
    ),
    "costo_envio": (
        "El envío estándar tiene un costo de **$49 MXN** y es **GRATIS** en compras mayores a **$399 MXN**."
    ),
    "soporte": (
        "Con gusto te apoyo. Puedes detallar tu inconveniente aquí o adjuntar una imagen del producto "
        "para canalizar tu caso con un asesor."
    ),
}

UMBRAL_CONFIANZA_VISION = 0.60


class NovaBotAgent:
    """Agente Inteligente Híbrido que coordina NLP, Visión por Computadora y reglas de retail."""

    def __init__(self, api_url: str):
        self.api_url = api_url.rstrip("/")

    def verificar_salud(self) -> tuple[bool, str]:
        try:
            resp = requests.get(f"{self.api_url}/health", timeout=5)
            if resp.status_code == 200:
                return True, "API en línea"
            return False, f"API respondió con código {resp.status_code}"
        except requests.exceptions.RequestException as e:
            logging.error(f"HEALTH_CHECK_ERROR | {e}")
            return False, "No se pudo conectar con la API Flask"

    def consultar_nlp(self, texto: str) -> dict:
        resp = requests.post(
            f"{self.api_url}/predict_text",
            json={"texto": texto},
            timeout=10
        )
        data = resp.json()
        if resp.status_code != 200:
            raise ValueError(data.get("error", "Error en servicio NLP"))
        return data

    def consultar_vision(self, archivo_bytes: bytes, nombre_archivo: str) -> dict:
        files = {"imagen": (nombre_archivo, archivo_bytes, "image/jpeg")}
        resp = requests.post(
            f"{self.api_url}/predict_image",
            files=files,
            timeout=15
        )
        data = resp.json()
        if resp.status_code != 200:
            raise ValueError(data.get("error", "Error en servicio de Visión"))
        return data

    def procesar_solicitud(self, texto: str = "", imagen_bytes: bytes = None, nombre_imagen: str = "") -> dict:
        """
        Coordina la ejecución según las entradas disponibles:
        - Solo texto -> Flujo NLP
        - Solo imagen -> Flujo Visión
        - Texto + Imagen -> Flujo Multimodal integrado
        """
        inicio = time.time()
        tiene_texto = bool(texto and texto.strip())
        tiene_imagen = imagen_bytes is not None

        if not tiene_texto and not tiene_imagen:
            return {
                "ok": False,
                "error": "Por favor escribe una consulta, sube una imagen o envía ambos.",
                "modo": "vacio"
            }

        try:
            resultado_nlp = None
            resultado_vision = None

            if tiene_texto:
                resultado_nlp = self.consultar_nlp(texto.strip())

            if tiene_imagen:
                resultado_vision = self.consultar_vision(imagen_bytes, nombre_imagen)

            # --- Razonamiento y síntesis de respuesta del Agente ---
            partes_respuesta = []
            modo = ""

            if tiene_texto and tiene_imagen:
                modo = "Multimodal (NLP + Visión)"
                intencion = resultado_nlp["intencion"]
                categoria = resultado_vision["categoria"]
                confianza = resultado_vision["confianza"]

                partes_respuesta.append(
                    f"Analicé tu mensaje (intención: **`{intencion}`**) junto con la imagen adjunta."
                )
                if confianza >= UMBRAL_CONFIANZA_VISION:
                    partes_respuesta.append(
                        f"El producto corresponde a la categoría **{categoria}** (confianza: **{confianza:.1%}**)."
                    )
                else:
                    partes_respuesta.append(
                        f"La imagen sugiere **{categoria}** con confianza moderada (**{confianza:.1%}**); "
                        "te recomiendo confirmar si pertenece a Bebidas, Botanas o Lácteos."
                    )
                partes_respuesta.append(
                    RESPUESTAS_INTENCION.get(intencion, "Puedo ayudarte con disponibilidad, envíos o soporte sobre este producto.")
                )

            elif tiene_texto:
                modo = "NLP (Texto)"
                intencion = resultado_nlp["intencion"]
                respuesta_base = RESPUESTAS_INTENCION.get(
                    intencion,
                    "He recibido tu consulta. ¿Podrías darme más detalles sobre el producto o pedido?"
                )
                partes_respuesta.append(f"**Intención detectada:** `{intencion}`\n\n{respuesta_base}")

            else:
                modo = "Visión por Computadora (Imagen)"
                categoria = resultado_vision["categoria"]
                confianza = resultado_vision["confianza"]
                if confianza >= UMBRAL_CONFIANZA_VISION:
                    partes_respuesta.append(
                        f"Producto clasificado en la categoría **{categoria}** con una confianza de **{confianza:.1%}**."
                    )
                else:
                    partes_respuesta.append(
                        f"Clasificación preliminar: **{categoria}** (**{confianza:.1%}**). "
                        "La confianza es baja; verifica que el producto esté bien iluminado o pertenezca a nuestro catálogo."
                    )

            latencia = round(time.time() - inicio, 3)
            respuesta_final = "\n\n".join(partes_respuesta)

            logging.info(
                f"OK | Modo={modo} | Latencia={latencia}s | "
                f"NLP={resultado_nlp.get('intencion') if resultado_nlp else 'N/A'} | "
                f"Vision={resultado_vision.get('categoria') if resultado_vision else 'N/A'}"
            )

            return {
                "ok": True,
                "modo": modo,
                "respuesta": respuesta_final,
                "nlp": resultado_nlp,
                "vision": resultado_vision,
                "latencia": latencia
            }

        except Exception as e:
            latencia = round(time.time() - inicio, 3)
            logging.error(f"ERROR | {str(e)} | Latencia={latencia}s")
            return {
                "ok": False,
                "error": f"No se pudo completar la operación: {str(e)}",
                "latencia": latencia
            }
