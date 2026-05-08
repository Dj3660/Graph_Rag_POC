import streamlit as st
from src.indexing import run_indexing
from src.graph_engine import graph_rag_agent
from src.database import fs_graph
from streamlit_agraph import agraph, Node, Edge, Config

st.set_page_config(page_title="Forensic GraphRAG", layout="wide")
st.title("🕵️ Forensic GraphRAG POC")

if st.sidebar.button("🔨 Re-build Knowledge Graph"):
    with st.spinner("Indexing..."):
        run_indexing()
        st.sidebar.success("Done!")

query = st.text_input("Query:", placeholder="e.g. Why is the Vanguard case a forgery?")

if st.button("Analyze") and query:
    res = graph_rag_agent.invoke({"question": query})
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📄 Document Context")
        st.info(res['graph_context'].split("=== GRAPH ===")[0])
    with col2:
        st.subheader("🕸️ Graph Relationships")
        graph_data = res['graph_context'].split("=== GRAPH ===")[1]
        st.success(graph_data if graph_data.strip() else "No graph links found for this specific query.")
        
    st.markdown("---")
    st.subheader("💡 Expert Conclusion")
    st.write(res['final_answer'])

    # Visual Map
    fs_graph.load_graph()
    nodes = [Node(id=n, label=n, size=15) for n in fs_graph.G.nodes()]
    edges = [Edge(source=s, target=t, label=d.get('relation','')) for s,t,d in fs_graph.G.edges(data=True)]
    if nodes:
        st.subheader("Knowledge Map")
        agraph(nodes=nodes, edges=edges, config=Config(width=1200, height=500, directed=True))