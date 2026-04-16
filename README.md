# Supply Chain Network Datasets

This repository provides synthetic supply chain network (SCN) datasets generated with the **SupplyNetPy** discrete event simulation library, together with the script used to produce them. The datasets are intended for machine learning research — in particular, training graph-based metamodels (surrogate models) that predict supply chain performance metrics from network topology and configuration, in place of expensive simulations.

## Repository Contents

```
1_data_generation/
    generate_random_scnet_dataset.py   # Generates individual .pt graphs via multiprocessing
    merger.py                          # Merges per-graph files into one dataset file
datasets/
    scn_dataset_1to5d_dto10r_100k_with_s1_node_type_tcrange100.pt
    scn_datasetunseen_10to15d_dto50r_10k_with_s1_node_type_tcrange100.pt
```

## About SupplyNetPy

[SupplyNetPy](https://pypi.org/project/SupplyNetPy/) is a Python library for modelling and simulating supply chain networks as discrete event systems. It provides building blocks for:

- **Nodes** — suppliers, distributors, and retailers, each with inventory, holding cost, buy/sell prices, and a replenishment policy (e.g. `SSReplenishment` with reorder point `s` and order-up-to level `S`).
- **Links** — directed edges between nodes with `cost` (per-unit transportation cost) and `lead_time` (delay in days).
- **Demands** — stochastic customer demand streams attached to retailer nodes, parameterised by inter-arrival time and order quantity.
- **Supplier selection policies** for retailers (e.g. `SelectAvailable`) with static or dynamic modes.
- **Simulation driver** — `simulate_sc_net(scnet, sim_time=...)` runs the network forward in time and records per-node and network-level statistics (inventory carry cost, spend cost, transportation cost, revenue, profit, fulfillment, shortage, etc.).

The library underpins all data in this repository: every sample is a *simulated* two-echelon network whose ground-truth performance metrics come from running the simulation for `simlen = 4000` time units.

## Datasets

Available datasets, their topology ranges, and the full graph schema are documented in [`datasets/DATASETS.md`](../datasets/DATASETS.md). Load a dataset with:

```python
import torch
dataset = torch.load("datasets/scn_dataset_1to5d_dto10r_100k_with_s1_node_type_tcrange100.pt",
                     weights_only=False)
```

## About the Generation Script

`1_data_generation/generate_random_scnet_dataset.py` builds the dataset in parallel with `multiprocessing.Pool`. Each worker:

1. Samples the number of distributors and retailers and instantiates a `TwoEchelonSC` — a supplier, a set of distributors, a set of retailers, and demand streams attached to retailers.
2. Generates random distributor→retailer links (`create_random_sc_network`), ensuring every retailer has at least one supplier.
3. Runs `snp.simulate_sc_net(..., sim_time=simlen)` to obtain per-node statistics.
4. Converts the network into a PyTorch Geometric `Data` object (`x`, `edge_index`, `edge_attr`, `node_type`, `y`, `y_graph`) and saves it as `scn_{i}.pt`.

`merger.py` then loads each per-graph file, appends it to a list, deletes the source file, and saves the combined dataset.

### Exporting human-readable graphs (`save_scn_to_jsonl`)

The `TwoEchelonSC` class also provides a `save_scn_to_jsonl(filename)` method that appends a JSON Lines record describing one simulated network. Each line contains:

- `nodes_info` — the supplier, distributors, retailers, and demand streams with their full configuration (capacity, holding cost, replenishment policy + parameters, buy/sell prices, etc.).
- `links_info` — every link with its source, sink, transportation cost, and lead time.
- `nodes_stats` — per-node statistics returned by SupplyNetPy (inventory levels, carry/spend/transport costs, revenue, profit, fulfillment, shortage, backorders, …).
- `demands_stats` — per-demand statistics.
- `net_stats` — network-level aggregates (total revenue, total cost, profit, total demand, fulfillment, waste, …).

This format is intended as a human-readable / language-model-friendly companion to the PyTorch `.pt` files: the `.pt` tensors are compact and ready for training, while the JSONL records preserve the full configuration and statistics for inspection or downstream analysis. The method must be called *after* `create_random_sc_network(...)` and `snp.simulate_sc_net(...)`; classes (e.g. the replenishment policy) are serialised by name.

```python
sc = TwoEchelonSC(num_distributors=3, num_retailers=9)
sc.create_random_sc_network(cost_range=(1, 100))
sc.supplynet = snp.simulate_sc_net(sc.supplynet, sim_time=4000)
sc.save_scn_to_jsonl("../datasets/graphs.jsonl")
```

### Reproducing a dataset

```bash
cd 1_data_generation
python generate_random_scnet_dataset.py   # writes scn_0.pt … scn_{N-1}.pt
python merger.py                          # merges into ../datasets/{dataset_filename}.pt
```

Both scripts must be edited to match the target dataset:

- **`generate_random_scnet_dataset.py`** — edit the configuration block near the bottom (`num_scnets`, `simlen`, `num_dist_range`, `num_ret_range`, capacity/replenishment/cost/lead-time/demand ranges).
- **`merger.py`** — edit `num_scnets` and `dataset_filename` to match.

The generator uses all available CPU cores minus one. Per-graph files are written to the current working directory, so run both scripts from `1_data_generation/`.

### Dependencies

- `SupplyNetPy` (simulation)
- `torch`, `torch_geometric` (graph data format)

## Citation

If you use these datasets, please cite the SupplyNetPy library and this repository.
