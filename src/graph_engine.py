import os
from typing import TypedDict, List
from openai import OpenAI
from langgraph.graph import StateGraph, END
from src.database import fs_graph
from src.vector_store import build_vector_store

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
v_db = build_vector_store()

class AgentState(TypedDict):
    question: str
    entities: List[str]
    graph_context: str
    final_answer: str

def extract_entities(state: AgentState):
    res = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": f"Extract main forensic subjects/inks/cases from: {state['question']}. Return only a comma-separated list."}]
    )
    return {"entities": [e.strip() for e in res.choices[0].message.content.split(",")]}

def hybrid_retrieval(state: AgentState):
    fs_graph.load_graph()
    
    # Vector Search
    docs = v_db.similarity_search(state['question'], k=2)
    v_text = "\n".join([f"[Doc]: {d.page_content}" for d in docs])
    
    # Graph Search (Improved Matching)
    g_facts = []
    all_nodes = list(fs_graph.G.nodes())
    
    for ent in state['entities']:
        # Partial match शोधणे (उदा. 'Vanguard' शोधल्यास 'Vanguard Forgery Case' सापडेल)
        matches = [n for n in all_nodes if ent.lower() in n.lower() or n.lower() in ent.lower()]
        
        for node in matches:
            for nb in fs_graph.G.neighbors(node):
                rel = fs_graph.G.get_edge_data(node, nb)[0]['relation']
                g_facts.append(f"- FACT: {node} {rel} {nb}")
                # 2-Hop insight
                for s_nb in fs_graph.G.neighbors(nb):
                    s_rel = fs_graph.G.get_edge_data(nb, s_nb)[0]['relation']
                    g_facts.append(f"  - LINKED: {nb} {s_rel} {s_nb}")

    context = f"=== VECTOR ===\n{v_text}\n\n=== GRAPH ===\n" + "\n".join(set(g_facts))
    return {"graph_context": context}

def generate_final(state: AgentState):
    prompt = f"Analyze the query using both vector and graph context. Find logical contradictions.\nContext: {state['graph_context']}\nQuestion: {state['question']}"
    res = client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": prompt}])
    return {"final_answer": res.choices[0].message.content}

builder = StateGraph(AgentState)
builder.add_node("extract", extract_entities); builder.add_node("retrieve", hybrid_retrieval); builder.add_node("gen", generate_final)
builder.set_entry_point("extract"); builder.add_edge("extract", "retrieve"); builder.add_edge("retrieve", "gen"); builder.add_edge("gen", END)
graph_rag_agent = builder.compile()