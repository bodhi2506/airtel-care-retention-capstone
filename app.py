"""Part E4: the care console. Run locally with: streamlit run app.py
Offline: no key, no network, and no public address is created."""
import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import ChunkStore, answer, chunk, load_articles


@st.cache_resource
def load_store_and_config():
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        config = json.load(f)
    store = ChunkStore(chunk(load_articles(), config["strategy"]))
    return store, config


store, config = load_store_and_config()

if "history" not in st.session_state:
    st.session_state.history = []

st.title("Care desk assistant")
st.caption("Answers come only from the help-centre articles (%s chunks, k=%d, threshold %.2f)."
           % (config["strategy"], config["k"], config["threshold"]))

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = "Blocked: %s" % decision
        st.warning(outcome)
    else:
        outcome = answer(store, question, config["k"], config["threshold"])
        if outcome in (FALLBACK, REFUSAL):
            st.error(outcome)
        else:
            st.success(outcome)
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("### History")
for item in st.session_state.history:
    st.sidebar.markdown("**Q:** %s  \n**A:** %s" % (item["question"], item["outcome"]))
    st.sidebar.divider()
