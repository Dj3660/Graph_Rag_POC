import networkx as nx
import pickle
import os

class ForensicGraph:
    def __init__(self):
        self.G = nx.MultiDiGraph()
        self.file_path = "data/graph_data.pkl"

    def add_entity(self, entity_id, label):
        # नोडचे नाव नेहमी लोअरकेसमध्ये साठवूया जेणेकरून सर्च सोपा होईल
        self.G.add_node(entity_id.strip(), label=label)

    def add_relation(self, source, target, relation_type):
        self.G.add_edge(source.strip(), target.strip(), relation=relation_type)

    def save_graph(self):
        os.makedirs("data", exist_ok=True)
        with open(self.file_path, 'wb') as f:
            pickle.dump(self.G, f)
        print(f"Graph saved to {self.file_path}")

    def load_graph(self):
        if os.path.exists(self.file_path):
            with open(self.file_path, 'rb') as f:
                self.G = pickle.load(f)
            return True
        return False

fs_graph = ForensicGraph()