import streamlit as st
from PIL import Image
from agente import NovaBotAgent

st.set_page_config(
    page_title="NovaBot - Asistente Inteligente Retail",
    page_icon="🛒",
    layout="wide"
)

# =====================================================
# ESTADO DE SESIÓN (HISTORIAL)
# =====================================================
if "historial" not in st.session_state:
    st.session_state["historial"] = []

# =====================================================
# BARRA LATERAL (CONFIGURACIÓN, ESTADO Y PRIVACIDAD)
# =====================================================
with st.sidebar:
    st.title("🛒 NovaBot")
    st.caption("Asistente Inteligente Multimodal para Retail")
    st.divider()

    api_url = st.text_input(
        "URL de la API Flask",
        value="http://127.0.0.1:5000",
        help="En local usa http://127.0.0.1:5000. En la nube pega la URL pública de Cloudflare Tunnel."
    )

    agente = NovaBotAgent(api_url=api_url)
    activo, mensaje_salud = agente.verificar_salud()

    if activo:
        st.success(f"Estado Backend: {mensaje_salud}")
    else:
        st.error(f"Estado Backend: {mensaje_salud}")

    st.divider()
    st.subheader("Aviso de Privacidad")
    st.info(
        "Las imágenes subidas se procesan únicamente en memoria para su clasificación "
        "y no se almacenan permanentemente."
    )

    if st.button("🗑️ Limpiar historial", use_container_width=True):
        st.session_state["historial"] = []
        st.rerun()

# =====================================================
# ENCABEZADO PRINCIPAL
# =====================================================
st.title("NovaBot · Atención al Cliente y Clasificación Visual")
st.markdown(
    "Escribe tu consulta, sube la fotografía de un producto (**Bebidas**, **Botanas** o **Lácteos**) "
    "o envía **ambos** para que el agente inteligente coordine la respuesta."
)

col_izq, col_der = st.columns([1, 1.3], gap="large")

with col_izq:
    st.subheader("1. Entrada de datos")
    imagen_subida = st.file_uploader(
        "Sube imagen de producto (opcional)",
        type=["jpg", "jpeg", "png"]
    )
    if imagen_subida is not None:
        st.image(Image.open(imagen_subida), caption=imagen_subida.name, width=240)

    texto_usuario = st.text_area(
        "Escribe tu consulta (opcional)",
        placeholder="Ej. ¿Cuál es el costo de envío? o ¿De qué categoría es este producto?",
        height=100
    )

    enviar = st.button("🚀 Consultar a NovaBot", type="primary", use_container_width=True)

with col_der:
    st.subheader("2. Respuesta del Agente Inteligente")

    if enviar:
        with st.spinner("Procesando solicitud con el agente inteligente..."):
            img_bytes = imagen_subida.getvalue() if imagen_subida is not None else None
            img_nombre = imagen_subida.name if imagen_subida is not None else ""

            resultado = agente.procesar_solicitud(
                texto=texto_usuario,
                imagen_bytes=img_bytes,
                nombre_imagen=img_nombre
            )

        if not resultado["ok"]:
            st.error(resultado["error"])
        else:
            st.success(f"Modo ejecutado: {resultado['modo']} · Tiempo: {resultado['latencia']} s")
            st.markdown(resultado["respuesta"])

            # Detalles técnicos explicables
            with st.expander("Ver detalle técnico de inferencia"):
                if resultado["nlp"]:
                    st.write("**Módulo NLP:**", resultado["nlp"])
                if resultado["vision"]:
                    st.write("**Módulo Visión:**", resultado["vision"])
                    st.bar_chart(resultado["vision"]["probabilidades"])

            st.session_state["historial"].insert(0, {
                "modo": resultado["modo"],
                "texto": texto_usuario if texto_usuario.strip() else "(Solo imagen)",
                "imagen": img_nombre if img_nombre else "(Sin imagen)",
                "respuesta": resultado["respuesta"],
                "latencia": f"{resultado['latencia']} s"
            })

# =====================================================
# HISTORIAL DE INTERACCIONES
# =====================================================
st.divider()
st.subheader("Historial de la sesión")
if not st.session_state["historial"]:
    st.caption("Aún no hay consultas en esta sesión.")
else:
    for item in st.session_state["historial"]:
        with st.container(border=True):
            st.caption(f"**Modo:** {item['modo']} | **Imagen:** {item['imagen']} | **Latencia:** {item['latencia']}")
            st.write(f"**Usuario:** {item['texto']}")
            st.markdown(item["respuesta"])
