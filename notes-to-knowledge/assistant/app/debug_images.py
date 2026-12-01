"""Dev UI: try the image encoding helper (P1-T07) on an uploaded image. No API call."""

import base64
import io

import streamlit as st
from PIL import Image, UnidentifiedImageError

from assistant.core.config import get_settings
from assistant.core.providers.images import ImageEncodingError, encode_image, image_hash


def render() -> None:
    with st.expander("Encodage image (P1-T07)"):
        cfg = get_settings().section("images")
        st.caption(f"Sans appel API. Réglages : images.max_side_px = {cfg['max_side_px']}, "
                   f"images.max_inline_bytes = {cfg['max_inline_bytes']}.")
        upload = st.file_uploader("Image", type=["png", "jpg", "jpeg", "webp"], key="debug_image_encoding")
        if upload is None:
            return
        try:
            img = Image.open(io.BytesIO(upload.getvalue()))
            img.load()
        except (UnidentifiedImageError, OSError) as e:
            st.error(f"Image illisible : {e}")
            return
        try:
            enc = encode_image(img)
        except ImageEncodingError as e:
            st.error(str(e))
            return

        limit = int(cfg["max_inline_bytes"])
        c = st.columns(4)
        c[0].metric("Taille d'origine", f"{img.size[0]}×{img.size[1]}", help=f"mode {img.mode}")
        c[1].metric("Après réduction", f"{enc.size[0]}×{enc.size[1]}")
        c[2].metric("Format", enc.format.upper() if enc.quality is None else f"JPEG q{enc.quality}")
        c[3].metric("Data URL", f"{len(enc.url):,} o".replace(",", " "),
                    delta=f"{len(enc.url) / limit:.0%} de {limit:,}".replace(",", " "), delta_color="off")
        st.text(f"image_hash : {image_hash(img)}")
        st.caption(f"Fichier envoyé : {len(upload.getvalue()):,} octets, mode {img.mode}.".replace(",", " "))
        encoded = Image.open(io.BytesIO(base64.b64decode(enc.url.split(",", 1)[1])))
        st.image(encoded, caption="Image encodée (décodée depuis la data URL)")
