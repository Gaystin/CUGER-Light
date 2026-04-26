# CUGER_light

**CUGER_light** is a lightweight implementation of the **[CUGER](https://github.com/Romeo-Leeyh/CUGER_building) (Convex Unified Graph Encoding Representation)** framework for **graph-based daylight prediction**.  
It focuses on converting building surface geometry into structured graphs and applying **GNN models** for physically informed daylight regression.

This repository is intended for **research, benchmarking, and extension**, rather than being a polished end-user tool.

---

## ✨ Key Features

- Convex surface–based graph representation for buildings  
- Explicit geometric and physical feature embedding  
- End-to-end pipeline: **geometry → graph → GNN → daylight prediction**
- Lightweight, modular codebase for rapid experimentation
- Designed for **PyTorch Geometric**

---

## 📁 Project Structure

```text
CUGER_light/
│
├── main.py                 # Training / evaluation entry point
├── dataset.py              # Dataset wrapper (PyG compatible)
├── LICENSE
├── README.md
│
├── prep/                   # Geometry & graph preprocessing
│   ├── graph.py            # Graph construction logic
│   ├── label.py            # Label processing
│
├── models/
│   └── EGCN.py              # Edge-aware GCN model
│
├── monitors/
│   └── get_memory.py       # GPU / memory monitoring utilities
```

## 🧠 Method Overview

CUGER_light follows a geometry-first graph learning paradigm:

1. **Convex surface encoding**
   
   Building envelopes are decomposed into convex surfaces with explicit geometric attributes.
2. **Graph construction**
   - Nodes represent surfaces (or faces)
   - Edges represent spatial adjacency or visibility relationships
   - Node / edge features encode geometry, material, and physical priors
3. **Graph Neural Network inference**
    
    An edge-aware GCN (EGCN) predicts daylight-related targets (e.g., daylight factor).

This design prioritizes physical interpretability and geometric consistency, rather than purely data-driven embeddings.

## ⚙️ Installation

### Requirements

- Python ≥ 3.9
- PyTorch
- PyTorch Geometric

Typical installation (example):

```cmd
pip install requirement.txt -r
```

⚠️ Exact dependency versions are not locked. This repo assumes users know how to manage their environment.

## 🚀 Usage

We prepare a mininal test data sample in example. you can run the workflow via single running the main.py

```cmd
python main.py
```

Core logic:
- Loads dataset from dataset.py
- Builds EGCN model from models/EGCN.py
- Runs training / testing loop

## 📄 Related Work

If you use or extend this code, please cite the related work:

[1] Z. Yu, Y. Li, J. Xiao, H. Zhou, and B. Lin, “Physical embedding on building surface spatial relationships shows better performance in graph-based daylight prediction,” Building and Environment, vol. 290, p. 114141, Feb. 2026, doi: 10.1016/j.buildenv.2025.114141.

or cite by BibTeX:

```bibtex
@article{yuPhysicalEmbeddingBuilding2026,
  title = {Physical Embedding on Building Surface Spatial Relationships Shows Better Performance in Graph-Based Daylight Prediction},
  author = {Yu, Zhexuan and Li, Yihui and Xiao, Jun and Zhou, Hao and Lin, Borong},
  year = 2026,
  month = feb,
  journal = {Building and Environment},
  volume = {290},
  pages = {114141},
  issn = {0360-1323},
  doi = {10.1016/j.buildenv.2025.114141},
  urldate = {2025-12-22},
  abstract = {Efficient daylight prediction in complex buildings remains challenging due to computational demands and oversimplified geometric representations. While data-driven methods accelerate simulation, they often overlook the sensitivity of architectural form and window placement. This study presents a graph-based framework that integrates physical daylighting principles with Graph Neural Networks. A hierarchical semantic grammar represents building topology, and dihedral angle-based edge encoding captures key geometric relationships between glazing and spaces. An adaptive edge-enhanced GCN aggregates multi-scale neighbor information for accurate light transport modeling, achieving an MSE of 0.0063, MAE of 0.0568, and an R2 above 0.99. In practice, the model takes only a building's graph as input and produces DF predictions within seconds, minimizing dependence on detailed modeling or parameter tuning and providing rapid, reliable daylight feedback for early-stage sustainable design.},
  keywords = {Building representation,Daylight prediction,Graph neural networks,Physical embedding},
}
```
