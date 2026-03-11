import os

import streamlit as st

from model_loader import CLASS_LABELS
from ui import inject_global_styles, inject_particles_background
from views import render_model_overview


def main() -> None:
    st.set_page_config(page_title="Model Overview — NeuVision AI", page_icon="🧩", layout="wide")
    inject_global_styles()

    with st.sidebar:
        particles = st.toggle("Animated particles", value=True)
        st.markdown("### Quick facts")
        st.caption(f"Classes: **{len(CLASS_LABELS)}**")
        st.caption(f"Model file: `{os.path.join('model','cnn_model.pth')}`")

    inject_particles_background(particles)
    render_model_overview()


if __name__ == "__main__":
    main()

