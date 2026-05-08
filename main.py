from src.indexing import run_indexing
from src.graph_engine import graph_rag_agent

def main():
    # 1. First, build the Graph in memory
    run_indexing()

    # 2. Query the Hybrid System
    query = "Why is the Vanguard case considered a property deed forgery?"
    print(f"\nQUERY: {query}\n")
    
    result = graph_rag_agent.invoke({"question": query})
    
    print("\n--- FINAL HYBRID RAG RESPONSE ---")
    print(result['final_answer'])

if __name__ == "__main__":
    main()