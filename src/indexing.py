import os
from openai import OpenAI
from dotenv import load_dotenv
from src.database import fs_graph

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def run_indexing():
    file_path = "data/fdi_asv_corpus.txt"
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    sections = [s.strip() for s in content.split("Section") if len(s.strip()) > 10]
    
    for section in sections:
        prompt = f"""
        Extract forensic entities and their relationships from this text.
        Format:
        Entity: [Name, Label]
        Relation: [Source, Target, Type]

        Text: {section}
        """
        res = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": "You are a Forensic Knowledge Graph Builder."},
                      {"role": "user", "content": prompt}]
        )
        
        for line in res.choices[0].message.content.split('\n'):
            line = line.strip()
            try:
                if "Entity:" in line:
                    p = line.split("[")[-1].split("]")[0].split(",")
                    if len(p) >= 2: fs_graph.add_entity(p[0].strip(), p[1].strip())
                elif "Relation:" in line:
                    p = line.split("[")[-1].split("]")[0].split(",")
                    if len(p) >= 3: fs_graph.add_relation(p[0].strip(), p[1].strip(), p[2].strip())
            except: continue

    fs_graph.save_graph()