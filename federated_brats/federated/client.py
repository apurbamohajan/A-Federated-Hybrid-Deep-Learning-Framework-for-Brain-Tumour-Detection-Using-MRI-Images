import copy
import torch
from torch.utils.data import DataLoader
from federated_brats.models.losses import DiceCELoss


class FederatedClient:
    def __init__(self, client_id, dataset, model, device,
                 lr=1e-4, local_epochs=3, batch_size=1):
        self.id      = client_id
        self.device  = device
        self.epochs  = local_epochs
        self.n       = len(dataset)
        self.loader  = DataLoader(dataset, batch_size=batch_size,
                                  shuffle=True, num_workers=0, pin_memory=False)
        self.model   = model.to(device)
        self.loss_fn = DiceCELoss(num_classes=4)
        self.lr      = lr

    def train(self, global_weights):
        """Load global weights, run local epochs, return updated weights + sample count."""
        import time
        start_time = time.time()
        
        self.model.load_state_dict(copy.deepcopy(global_weights))
        self.model.train()

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr,
                                     weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs)

        epoch_losses = []
        for epoch in range(self.epochs):
            epoch_start = time.time()
            batch_loss = 0.0
            batch_count = 0
            
            for img, seg in self.loader:
                img = img.to(self.device)
                seg = seg.to(self.device)
                optimizer.zero_grad()
                pred = self.model(img)
                loss = self.loss_fn(pred, seg)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                batch_loss += loss.item()
                batch_count += 1
                
            scheduler.step()
            avg = batch_loss / max(len(self.loader), 1)
            epoch_losses.append(avg)
            epoch_time = time.time() - epoch_start
            print(f"    [{self.id}] epoch {epoch+1}/{self.epochs}  loss={avg:.4f}  time={epoch_time:.1f}s")

        total_time = time.time() - start_time
        print(f"    [{self.id}] completed in {total_time:.1f}s")
        return self.model.state_dict(), self.n, epoch_losses
