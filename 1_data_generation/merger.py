import torch
import time
import os

num_scnets = 100000
scn_dataset = []
dataset_filename = f'../datasets/scn_dataset_1to5d_dto10r_100k_with_s1_node_type_tcrange100.pt'

start_time = time.time()
print(f"{time.ctime(start_time)}: started gathering datapoints.")
for i in range(num_scnets):
    scn_data = torch.load(f'scn_{i}.pt', weights_only=False)
    # remove the file after loading
    scn_dataset.append(scn_data)
    os.remove(f'scn_{i}.pt')
print(f"{time.ctime(time.time())}: all data loaded. Saving into a single file...")
torch.save(scn_dataset, dataset_filename)
end_time = time.time()
print(f"{time.ctime(end_time)}: saved! (exe time = {end_time-start_time} sec)")