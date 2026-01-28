import streamlit as st

pg=st.navigation([st.Page('eda_iris.py',title='Iris Data'),
                 st.Page('pred_iris.py',title='Species Prediction')])

pg.run()