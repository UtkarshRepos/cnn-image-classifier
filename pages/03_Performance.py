import os
import streamlit as st

from ui import inject_global_styles, inject_particles_background
from views import render_performance


def main() -> None:
    st.set_page_config(page_title="Performance — NeuVision AI", page_icon="📈", layout="wide")
    inject_global_styles()

    with st.sidebar:
        particles = st.toggle("Animated particles", value=True)
        st.markdown("### Artifacts")
        st.caption("Drop files into `assets/` to populate this page automatically.")

    inject_particles_background(particles)
    render_performance()


if __name__ == "__main__":
    main()

