import multiprocessing as mp
import SupplyNetPy.Components as snp
import random
import torch
from torch_geometric.data import Data
import time
import json

class TwoEchelonSC:
    def __init__(self,
                 num_distributors = 3,
                 num_retailers = 9,
                 distributor_cap = (100,200),
                 distributor_replenish_s = (50,100),
                 distributor_holding_c = (0.1,0.6),
                 retailer_cap = (50,100),
                 retailer_replenish_s = (10,50),
                 retailer_holding_c = (0.4,1),
                 demand_arrival = 1,
                 demand_quantity = (1,30),
                 cost_range=(1, 20), 
                 lead_time_range=(1, 5),
                 product_sell_p = 100,
                 product_buy_p = 90) -> None:

        self.stats_keys = ["available_inv","avg_available_inv","inventory_carry_cost","inventory_spend_cost","inventory_waste","transportation_cost","revenue","total_cost","profit","demand_by_customers","fulfillment_received_by_customers","demand_by_site","fulfillment_received_by_site","total_demand","total_fulfillment_received","shortage","backorders","avg_cost_per_order","avg_cost_per_item"]

        self.num_distributors = num_distributors
        self.num_retailers = num_retailers

        self.distributors = []
        self.retailers = []
        self.demands = []
        self.links = []

        self.edge_index = []
        self.edge_attr = []
        

        self.supplier1 = {'ID': 'S1', 'name': 'Supplier1', 'node_type': 'infinite_supplier'}

        for i in range(self.num_distributors):
            capacity = random.randint(*distributor_cap)
            self.distributors.append({'ID': f'D{i+1}', 'name': f'Distributor{i+1}', 'node_type': 'distributor',
                                'capacity': float('Inf'), 'initial_level':capacity, 'inventory_holding_cost': random.uniform(*distributor_holding_c),
                                'replenishment_policy': snp.SSReplenishment, 'policy_param': {'s': random.randint(distributor_replenish_s[0],capacity), 'S': capacity},
                                'product_buy_price':product_buy_p, 'product_sell_price':product_sell_p})
            
        for i in range(self.num_distributors):
            cost = random.randint(*cost_range)
            lead_time = random.randint(*lead_time_range)
            self.links.append({'ID': f'L_S1_D{i+1}', 'source': 'S1', 'sink': f'D{i+1}','cost': cost, 'lead_time': lead_time})
            self.edge_index.append([0,i+1]) # add supplier node details
            self.edge_attr.append([cost, lead_time])

        for i in range(self.num_retailers):
            capacity = random.randint(*retailer_cap)
            self.retailers.append({'ID': f'R{i+1}', 'name': f'Retailer{i+1}', 'node_type': 'retailer',
                            'capacity': float('Inf'), 'initial_level':capacity, 'inventory_holding_cost': random.uniform(*retailer_holding_c),
                            'replenishment_policy': snp.SSReplenishment, 'policy_param': {'s': random.randint(retailer_replenish_s[0],capacity), 'S': capacity},
                            'supplier_selection_policy': snp.SelectAvailable, 'supplier_selection_mode':'dynamic',
                            'product_buy_price':product_sell_p, 'product_sell_price':product_sell_p + random.randint(1,10)})
        
        for i in range(self.num_retailers):
            self.demands.append({'ID': f'd{i+1}', 'name': f'Demand{i+1}', 'order_arrival_model': demand_arrival,
                            'order_quantity_model': random.randint(*demand_quantity), 'demand_node': f'R{i+1}', 'consume_available': True})

    def add_link(self, distributor, retailer, cost, lead_time):
        self.links.append({'ID': f'L_{distributor["ID"]}_{retailer["ID"]}', 'source': distributor['ID'], 'sink': retailer['ID'], 'cost': cost, 'lead_time': lead_time})
        row = self.distributors.index(distributor) + 1
        col = self.retailers.index(retailer) + self.num_distributors + 1
        self.edge_index.append([row,col])
        self.edge_attr.append([cost, lead_time])

    def choose_edges_evenly(self,cost_range,lead_time_range,denseness,add_extra_edges=True):
        # first k retailers goes to first distributor, next k to second and so on
        k = self.num_retailers//self.num_distributors # divide total num of retailers among distributors evenly
        distributor_idx = 0
        retailer_idx = 0
        while distributor_idx < self.num_distributors:
            distributor = self.distributors[distributor_idx]
            for retailer in self.retailers[retailer_idx:retailer_idx+k]:
                cost = random.randint(*cost_range)
                lead_time = random.randint(*lead_time_range)
                self.add_link(distributor, retailer, cost, lead_time)
            distributor_idx += 1
            if retailer_idx + k <= self.num_retailers:
                retailer_idx += k
            else:
                break
        while retailer_idx < self.num_retailers: # check if any retailers are left (when num_retailers is not perfectly divisible by num_distributors)
            distributor = random.choice(self.distributors)
            retailer = self.retailers[retailer_idx]
            cost = random.randint(*cost_range)
            lead_time = random.randint(*lead_time_range)
            self.add_link(distributor, retailer, cost, lead_time)
            retailer_idx += 1
        if not add_extra_edges:
            return
        total_possible_edges = self.num_distributors * self.num_retailers
        desired_num_edges = int(total_possible_edges * denseness)
        current_num_edges = len(self.links) - self.num_distributors # exclude supplier to distributor links
        additional_edges_needed = desired_num_edges - current_num_edges
        existing_edges = set((link['source'], link['sink']) for link in self.links if link['source'] != 'S1')
        while additional_edges_needed > 0:
            distributor = random.choice(self.distributors)
            retailer = random.choice(self.retailers)
            edge = (distributor['ID'], retailer['ID'])
            if edge not in existing_edges:
                cost = random.randint(*cost_range)
                lead_time = random.randint(*lead_time_range)
                self.add_link(distributor, retailer, cost, lead_time)
                existing_edges.add(edge)
                additional_edges_needed -= 1
    
    def choose_edges_randomly(self,cost_range,lead_time_range,denseness):
        possible_edges = [(d['ID'], r['ID']) for d in self.distributors for r in self.retailers] # list all possible edges
        selected_edges = random.sample(possible_edges, k=max(int(len(possible_edges) * denseness), len(self.retailers))) # sample without replacement
        
        for retailer in self.retailers: # ensure each retailer has at least one connection
            if not any(edge[1] == retailer['ID'] for edge in selected_edges):
                distributor = random.choice(self.distributors)
                selected_edges.append((distributor['ID'], retailer['ID']))

        for edge in selected_edges: # create links based on selected edges
            distributor_id, retailer_id = edge
            distributor = next(d for d in self.distributors if d['ID'] == distributor_id)
            retailer = next(r for r in self.retailers if r['ID'] == retailer_id)
            cost = random.randint(*cost_range)
            lead_time = random.randint(*lead_time_range)
            self.add_link(distributor, retailer, cost, lead_time)

    def choose_random_r_for_each_d(self,cost_range,lead_time_range,denseness):
        num_retailers_per_distributor = self.num_retailers // self.num_distributors
        ret_index = 0
        num_distr = 2
        for distributor in self.distributors:
            num_connections = random.randint(1, num_retailers_per_distributor)
            connected_retailers = self.retailers[ret_index:ret_index+num_connections]
            #print(f"distributor {distributor['ID']} ret_index = {ret_index}, num_conn = {num_connections} remaining: {self.num_retailers - num_connections - ret_index}")
            ret_index += num_connections
            for retailer in connected_retailers:
                cost = random.randint(*cost_range)
                lead_time = random.randint(*lead_time_range)
                self.add_link(distributor, retailer, cost, lead_time)
            num_retailers_per_distributor = self.num_retailers - ret_index - self.num_distributors + num_distr
            num_distr += 1

        for retailer in self.retailers: # ensure each retailer has at least one connection
            if not any(link['sink'] == retailer['ID'] for link in self.links if link['source'] != 'S1'):
                distributor = random.choice(self.distributors)
                cost = random.randint(*cost_range)
                lead_time = random.randint(*lead_time_range)
                self.add_link(distributor, retailer, cost, lead_time)
        
    def create_random_sc_network(self, cost_range, lead_time_range=(1, 10), denseness=0.60, choose_edges_evenly=True, add_extra_edges=True):
        # reset
        self.links = self.links[:self.num_distributors] # keep links from supplier to distributors, remove others
        if choose_edges_evenly:
            self.choose_edges_evenly(cost_range, lead_time_range, denseness, add_extra_edges)
        else:
            #self.choose_edges_randomly(cost_range, lead_time_range, denseness)
            self.choose_random_r_for_each_d(cost_range, lead_time_range, denseness)
        self.supplynet = snp.create_sc_net(nodes=[self.supplier1, *self.distributors, *self.retailers],
                                     links=self.links,
                                     demands=self.demands)
        return self.supplynet
    
    def reset_network_sim_time(self):
        # simpy env time cannot be reset to zero - create a new sc with same config with different env
        self.supplynet = snp.create_sc_net(nodes=[self.supplier1, *self.distributors, *self.retailers],
                                     links=self.links,
                                     demands=self.demands)
        return self.supplynet
    
    def save_scn_to_jsonl(self,filename="../datasets/graphs.jsonl"): # save (add) the supply chain network information to given jsonl file
        # make sure to call this after creating and simulating the network to get stats
        if not self.supplynet:
            raise ValueError("Supply network not created yet. Please create the supply network first.")
        if "revenue" not in self.supplynet.keys():
            raise ValueError("Supply network not simulated yet. Please simulate the supply network first.")
        # add nodes, links, demands info and stats
        self.supplynet['nodes_info'] = [self.supplier1, *self.distributors, *self.retailers, *self.demands]
        self.supplynet['links_info'] = self.links
        self.supplynet['nodes_stats'] = [node.stats.get_statistics() for node in self.supplynet['nodes'].values()]
        self.supplynet['demands_stats'] = [demand.stats.get_statistics() for demand in self.supplynet['demands'].values()]
        self.supplynet['net_stats'] = {key: val for key, val in self.supplynet.items() if key in self.stats_keys}
        scnet_graph_details = {key: val for key, val in self.supplynet.items() if key in ['nodes_info', 'links_info', 'nodes_stats', 'demands_stats', 'net_stats']}

        def convert_to_serializable(obj):
            if isinstance(obj, type):
                # If it's a class, return its name
                return f"{obj.__name__}"
            if isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [convert_to_serializable(v) for v in obj]
            return obj

        scnet_graph_details = convert_to_serializable(scnet_graph_details)
        with open(filename, "a") as f:
            json.dump(scnet_graph_details, f)
            f.write("\n")
        return
		
# let us create a dataset with 10000 points 
# every data point is a SC network with eight nodes (2 distributors and 5 retailers), with different configurations
# also links from distributors to retailers are changed 

def get_features_x_y(x, y, scnet, node_id_pre):
    global simlen
    node_index = 1
    for node_id, node in scnet['nodes'].items():
        id = node_id_pre+str(node_index)
        if(id == node_id):
            # node initial feature vector
            demand_per_day = 0 if 'R' not in id else scnet['demands'][f'd{str(node_index)}'].order_quantity_model()/scnet['demands'][f'd{str(node_index)}'].order_arrival_model()
            x.append([node.replenishment_policy.params['S'],
                      node.replenishment_policy.params['s'],
                      node.inventory.holding_cost,
                      demand_per_day,
                      node.sell_price])
            # node final feature vector
            y.append([node.stats.inventory_carry_cost/simlen, 
                      node.stats.inventory_spend_cost/simlen,
                      node.stats.transportation_cost/simlen,
                      node.stats.revenue/simlen,
                      node.stats.profit/simlen])
            node_index += 1 

def create_single_scnet(index):
    """
    Worker function for multiprocessing.
    Each call creates and simulates one random TwoEchelonSC network.
    """
    global num_dist_range, num_ret_range, d_cap_range, d_replenish_range, r_cap_range, r_replenish_range, simlen, transport_cost_range, lead_time_range, demand_quantity_range
    num_dist = random.randint(num_dist_range[0], num_dist_range[1])
    num_ret = random.randint(num_dist, num_ret_range[1]) # ensure num_ret >= num_dist
    random_two_echelon_sc = TwoEchelonSC(num_distributors=num_dist, num_retailers=num_ret, 
                                         distributor_cap = d_cap_range,
                                         distributor_replenish_s = d_replenish_range,
                                         retailer_cap = r_cap_range,
                                         retailer_replenish_s = r_replenish_range,
                                         cost_range = transport_cost_range,
                                         lead_time_range = lead_time_range,
                                         demand_quantity = demand_quantity_range)

    scnet = random_two_echelon_sc.create_random_sc_network(cost_range=transport_cost_range, choose_edges_evenly=False)
    scnet = snp.simulate_sc_net(scnet, sim_time=simlen, logging=False)

    edge_index = torch.tensor(random_two_echelon_sc.edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(random_two_echelon_sc.edge_attr, dtype=torch.float)

    x, y = [[0,0,0,0,0]], [[0,0,0,0,0]] # initialize with supplier node in/out feature vector
    get_features_x_y(x, y, scnet, 'D')
    get_features_x_y(x, y, scnet, 'R')
    
    x=torch.tensor(x, dtype=torch.float)
    y=torch.tensor(y, dtype=torch.float)
    
    node_types = [0]
    node_types.extend([1 for d in range(0,random_two_echelon_sc.num_distributors)])
    node_types.extend([2 for d in range(0,random_two_echelon_sc.num_retailers)])
    node_type_idx = torch.tensor(node_types, dtype=torch.long)
    
    scn_data = Data(x=x, 
                    node_type = node_type_idx,
                    edge_index=edge_index, 
                    edge_attr=edge_attr, 
                    y=y,
                    y_graph = torch.sum(y, dim=0))

    torch.save(scn_data,f'scn_{index}.pt')

# Configuration for dataset generation
num_scnets = 100000
simlen = 4000
num_dist_range = (1,5)
num_ret_range = (5,10)
d_cap_range = (200,1000)
d_replenish_range = (200,1000)
r_cap_range = (10,200)
r_replenish_range = (10,200)
transport_cost_range = (1,100)
lead_time_range = (1,10)
demand_quantity_range = (1,30)

# Recommended guard for multiprocessing on Windows/Mac/Linux
num_workers = mp.cpu_count() - 1  # use all but one core
start_time = time.time()
print(f"{time.ctime(start_time)}:Using {num_workers} parallel workers...")

pool = mp.Pool(processes=num_workers)
pool.map(create_single_scnet, range(num_scnets))

end_time = time.time()
print(f"{time.ctime(end_time)}:Time expended: {end_time-start_time:.4f} sec.")