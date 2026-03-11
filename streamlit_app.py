"""
Compatibility entrypoint.

Prefer running `streamlit run app.py`.
This file remains for existing deployment configs that still point to `streamlit_app.py`.
"""

from app import main

main()