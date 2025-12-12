import torch

def calc_batch_loss(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0,1), target_batch.flatten(), ignore_index = -100)
    return loss

def calc_loader_loss(data_loader, model, device, num_batches = None):
    total_loss = 0

    for batch_index, (input_batch, target_batch) in enumerate(data_loader):
        if batch_index >= num_batches:
            break
        else:
            batch_loss = calc_batch_loss(input_batch, target_batch, model, device)
            total_loss += batch_loss.item()
    return total_loss / num_batches