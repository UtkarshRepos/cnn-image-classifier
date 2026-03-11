import streamlit as st

from ui import inject_global_styles, inject_particles_background
from views import render_home


APP_TITLE = "NeuVision AI — CNN Image Classifier"

def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🧠", layout="wide", initial_sidebar_state="collapsed")
    inject_global_styles()

    with st.sidebar:
        particles = st.toggle("Animated particles", value=True)

    inject_particles_background(particles)
    render_home()


if __name__ == "__main__":
    main()

