import streamlit as st

from ui import inject_global_styles, inject_particles_background
from views import render_home, render_model_overview, render_performance


APP_TITLE = "NeuVision AI — CNN Image Classifier"


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🧠", layout="wide", initial_sidebar_state="collapsed")
    inject_global_styles()

    with st.sidebar:
        particles = st.toggle("Animated particles", value=True)

    inject_particles_background(particles)

    tabs = st.tabs(["Home", "Model Overview", "Performance"])
    with tabs[0]:
        render_home()
    with tabs[1]:
        render_model_overview()
    with tabs[2]:
        render_performance()

    st.markdown(
        """
        <div class="footer">
          Tip: run the app with <span class="mono">streamlit run app.py</span>. Multipage files are also available in <span class="mono">pages/</span>.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

