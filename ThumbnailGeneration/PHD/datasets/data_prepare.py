import torch

def collate_fn(batch):
    collated = {}
    for key in batch[0].keys():
        items = [b[key] for b in batch]
        if items[0] is None:
            collated[key] = None
        else:
            collated[key] = torch.stack(items)
    return collated
