import copy
import torch


class FederatedServer:
    def __init__(self, global_model):
        self.model = global_model

    def aggregate(self, client_updates):
        """
        FedAvg: weighted average of client weights proportional to dataset size.
        client_updates: list of (state_dict, n_samples, losses)
        """
        total_samples = sum(n for _, n, _ in client_updates)
        global_state  = copy.deepcopy(client_updates[0][0])

        for key in global_state.keys():
            global_state[key] = torch.stack([
                sd[key].float() * (n / total_samples)
                for sd, n, _ in client_updates
            ]).sum(dim=0)

        self.model.load_state_dict(global_state)
        return self.model.state_dict()

    def save(self, path):
        torch.save(self.model.state_dict(), path)
        print(f"Global model saved → {path}")
