import torch
import torch.nn.functional as F
from tqdm import tqdm
from util.env import get_device
from test import test  # assuming your test function returns (loss, metrics_dict)

def loss_func(y_pred, y_true):
    loss = F.mse_loss(y_pred, y_true, reduction='mean')
    return loss


def move_batch_to_device(x, labels, edge_index, device):
    x = x.float().to(device)
    labels = labels.float().to(device)
    edge_index = edge_index.long().to(device)
    return x, labels, edge_index


def train(model=None, save_path='', config={}, train_dataloader=None, val_dataloader=None,
          feature_map={}, test_dataloader=None, test_dataset=None, dataset_name='swat', train_dataset=None):

    lr = float(config.get('lr', 0.001))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=config['decay'])
    device = get_device()

    epoch_num = config['epoch']
    early_stop_win = 10
    stop_improve_count = 0
    min_loss = float('inf')

    train_loss_list = []

    for epoch in range(epoch_num):
        model.train()
        running_loss = 0.0
        total_samples = 0

        # tqdm progress bar for batches in this epoch
        with tqdm(train_dataloader, unit="batch") as tepoch:
            tepoch.set_description(f"Epoch {epoch+1}/{epoch_num}")

            for x, labels, attack_labels, edge_index in tepoch:
                x, labels, edge_index = move_batch_to_device(x, labels, edge_index, device)

                optimizer.zero_grad()
                out = model(x, edge_index).float()
                loss = loss_func(out, labels)
                loss.backward()
                optimizer.step()

                train_loss_list.append(loss.item())
                running_loss += loss.item() * x.size(0)
                total_samples += x.size(0)


                avg_loss = running_loss / total_samples
        

                tepoch.set_postfix(
                    loss=f"{avg_loss:.6f}",
                )

        # Validation after each epoch
        if val_dataloader is not None:
            val_loss, val_metrics = test(model, val_dataloader)
            print(f"Validation loss: {val_loss:.6f}", flush=True)

            if val_loss < min_loss:
                torch.save(model.state_dict(), save_path)
                min_loss = val_loss
                stop_improve_count = 0
            else:
                stop_improve_count += 1

            if stop_improve_count >= early_stop_win:
                print("Early stopping triggered.")
                break
        else:
            # Save best model on training loss if no val set
            if running_loss < min_loss:
                torch.save(model.state_dict(), save_path)
                min_loss = running_loss

    return train_loss_list
