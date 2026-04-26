import torch
import pandas as pd
import json
import os
import csv
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data, Dataset

from prep import graph, label

class BuildingDataset(Dataset):
    def __init__(self, prep_dir, save_dir=None):
        super().__init__()
        self.prep_dir = prep_dir
        self.save_dir = save_dir

        self.building_names = sorted([
            d for d in os.listdir(prep_dir)
            if os.path.isdir(os.path.join(prep_dir, d))
        ])

        self.data_list = []
        self.node_counts = []

        self._load_all_data()

    def _load_all_data(self):
        labels = []
        for name in self.building_names:
            with open(f"{self.prep_dir}/{name}/label.json") as f:
                labels.append([json.load(f)["Daylight Factor"]])

        self.df_scaler = StandardScaler().fit(labels)

        for name in self.building_names:
            folder = f"{self.prep_dir}/{name}"

            node_df = pd.read_csv(f"{folder}/node_features.csv").fillna(0)
            x = torch.tensor(
                StandardScaler().fit_transform(node_df.iloc[:, 1:].values),
                dtype=torch.float32
            )
            self.node_counts.append(len(node_df))

            edge_attr = torch.tensor(
                StandardScaler().fit_transform(
                    pd.read_csv(f"{folder}/edge_attrs.csv").fillna(0).values
                ),
                dtype=torch.float32
            )

            edge_index = torch.tensor(
                pd.read_csv(f"{folder}/edge_index.csv", header=None).values,
                dtype=torch.long
            )

            with open(f"{folder}/label.json") as f:
                y = torch.tensor(
                    self.df_scaler.transform([[json.load(f)["Daylight Factor"]]])[0],
                    dtype=torch.float32
                )

            self.data_list.append(
                Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
            )

        self.node_counts = np.array(self.node_counts)

    def len(self):
        return len(self.data_list)

    def get(self, idx):
        return self.data_list[idx]

def get_building_names_from_root(root_dir):
    graph_root = os.path.join(root_dir, "graph")
    return sorted(
        d for d in os.listdir(graph_root)
        if os.path.isdir(os.path.join(graph_root, d))
    )

def preprocess(root_dir, prep_dir):
    building_names = get_building_names_from_root(root_dir)
    for name in building_names:
        G = graph.json_to_graph(f"{root_dir}/graph/{name}")

        G = graph.enforce_space_isolated_cliques(G)
        G = graph.xi_calculation(G)
        G = graph.add_material_properties(G)

        graph.graph_to_datacsv(G, f"{prep_dir}/{name}")

        data = label.calculate_average(f"{root_dir}/results/{name}.json")
        label.label_to_datajson(data, f"{prep_dir}/{name}")

        

            


