# Datasets

This folder contains synthetic supply chain network datasets generated with [SupplyNetPy](https://pypi.org/project/SupplyNetPy/). Each file is a list of PyTorch Geometric `Data` objects serialised with `torch.save`.

```python
import torch
dataset = torch.load("scn_dataset_1to5d_dto10r_100k_with_s1_node_type_tcrange100.pt",
                     weights_only=False)
print(len(dataset), dataset[0])
```

## Graph Schema (per sample)

<img src="img/scn_ex.png" alt="Example two-echelon supply chain network in the dataset" width="70%">

*An example network. A single supplier `S` (infinite inventory) feeds the distributors `D1`–`D3`, which feed the retailers `R1`–`R5`, which in turn serve deterministic per-retailer demand `d`. The annotations map directly onto the schema below: node features `x` (e.g. `D3`'s capacity/order-up-to `S`, reorder point `s`, sell price, holding cost, demand), edge features `edge_attr` (e.g. edge `D1 → R1`'s lead time and transport cost), and per-node targets `y` (`R5`'s carry/spend/transport cost, revenue, profit).*

| Field | Shape | Description |
|---|---|---|
| `x` | `(num_nodes, 5)` | Node features: `[S, s, inventory_holding_cost, demand_per_day, sell_price]` |
| `node_type` | `(num_nodes,)` | Integer type: `0 = supplier`, `1 = distributor`, `2 = retailer` |
| `edge_index` | `(2, num_edges)` | Directed adjacency (source → sink) |
| `edge_attr` | `(num_edges, 2)` | Edge features: `[transportation_cost, lead_time]` |
| `y` | `(num_nodes, 5)` | Per-node targets: `[carry_cost, spend_cost, transport_cost, revenue, profit]`, averaged per simulation time unit |
| `y_graph` | `(5,)` | Sum of `y` over nodes (graph-level target) |

Node ordering is always `[S1, D1, D2, …, R1, R2, …]`. The supplier `S1` is node index `0`, with its `x` and `y` rows zeroed — suppliers in this model have infinite capacity, no inventory policy, and no cost statistics, but the node is kept so the graph remains connected.

## Naming Convention

`scn_dataset[unseen]_{D}d_{d}to{R}r_{N}k_with_s1_node_type_tcrange{T}.pt`

- `D`, `d..R` — range of distributors / retailers sampled per graph
- `N` — number of samples (thousands)
- `tcrange{T}` — transportation cost sampled from `[1, T]`
- `unseen` prefix — out-of-distribution split with larger topology than the in-distribution training set

## Available Datasets

### `scn_dataset_1to5d_dto10r_100k_with_s1_node_type_tcrange100.pt`

| | |
|---|---|
| Graphs | 100,000 |
| Distributors per graph | 1 – 5 |
| Retailers per graph | 5 – 10 (≥ num_distributors) |
| Purpose | In-distribution training / evaluation |

**Sampling ranges:**

| Parameter | Range |
|---|---|
| Distributor capacity & order-up-to `S` | 200 – 1000 |
| Distributor reorder point `s` | 200 – `S` |
| Retailer capacity & `S` | 10 – 200 |
| Retailer reorder point `s` | 10 – `S` |
| Distributor holding cost | 0.1 – 0.6 |
| Retailer holding cost | 0.4 – 1.0 |
| Transportation cost | 1 – 100 |
| Lead time | 1 – 10 |
| Demand order quantity (per retailer) | 1 – 30 units / time unit |
| Product sell price (distributor → retailer) | 100 |
| Retailer markup | +1 … +10 |
| Simulation length | 4000 time units |

Edges are generated with a per-distributor random-retailer allocation that guarantees every retailer has at least one incoming link; `S1` feeds every distributor.

---

### `scn_datasetunseen_10to15d_dto50r_10k_with_s1_node_type_tcrange100.pt`

| | |
|---|---|
| Graphs | 10,000 |
| Distributors per graph | 10 – 15 |
| Retailers per graph | up to 50 (≥ num_distributors) |
| Purpose | Out-of-distribution generalization testing |

Sampling ranges for capacities, costs, lead time, demand, and simulation length match the in-distribution dataset above; only the topology scale differs.

---

## Adding New Datasets

When adding a new file to this folder, append a new section to this document with:

1. The filename.
2. Number of graphs, distributor range, retailer range.
3. Intended purpose (training, in-distribution test, OOD split, etc.).
4. Any sampling ranges that differ from the defaults above.
5. Anything non-standard about the generation procedure (different edge-selection mode, altered `simlen`, etc.).

See [`../1_data_generation/generate_random_scnet_dataset.py`](../1_data_generation/generate_random_scnet_dataset.py) for the script used to generate all datasets in this folder.
