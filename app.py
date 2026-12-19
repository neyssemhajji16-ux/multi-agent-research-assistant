import streamlit as st

from agents import answer, build_graph

st.set_page_config(page_title="Research Agents", layout="wide")
st.title("Assistant multi-agents de recherche scientifique")

with st.sidebar:
    topic = st.text_input("Sujet de recherche (en anglais)", placeholder="text-to-SQL small language models")
    n = st.slider("Articles arXiv", 0, 5, 3)
    files = st.file_uploader("Vos PDF", type="pdf", accept_multiple_files=True)
    run = st.button("Lancer l'analyse", type="primary")

if run:
    if not topic:
        st.warning("Saisissez un sujet de recherche.")
        st.stop()
    state = {"topic": topic, "n": n, "uploads": [(f.name, f.getvalue()) for f in files or []]}
    labels = {"research": "Recherche", "analysis": "Analyse",
              "compare": "Comparaison", "write_report": "Rapport"}
    try:
        with st.status("Les agents travaillent...") as status:
            for update in build_graph().stream(state, stream_mode="updates"):
                for node, values in update.items():
                    state.update(values)
                    st.write(f"Agent {labels[node]} : terminé")
            status.update(label="Analyse terminée", state="complete")
        st.session_state.result = state
    except Exception as e:
        st.error(f"Échec : {e}. Vérifiez qu'Ollama est lancé et le modèle téléchargé.")

result = st.session_state.get("result")
if not result:
    st.info("Saisissez un sujet ou importez des PDF, puis lancez l'analyse.")
    st.stop()

report_tab, table_tab, qa_tab = st.tabs(["Rapport", "Comparaison", "Questions"])
with report_tab:
    st.download_button("Télécharger le rapport", result["report"], "report.md")
    st.markdown(result["report"])
with table_tab:
    st.dataframe([{k: v for k, v in a.items() if k != "pages"} for a in result["analyses"]])
with qa_tab:
    question = st.text_input("Question sur les articles")
    if question:
        st.markdown(answer(result["store"], question, [p["id"] for p in result["papers"]]))
