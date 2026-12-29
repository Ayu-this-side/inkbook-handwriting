"""Read private search checkpoints only when the user requests them."""
from functools import lru_cache
import torch
from hybrid import ROOT, inputs, run, ann, Hybrid
from cnn import CNN
from rnn import RNN

@lru_cache(maxsize=4)
def load(name, original=False):
    constructor = {"ann": ann, "hybrid": Hybrid, "cnn": CNN, "rnn": RNN}[name]
    path = ROOT / "data" / "search" / (name + ".pt")
    updated = ROOT / "data" / "letters" / (name + ".pt")
    if not original and updated.is_file():
        path = updated
    checkpoint = torch.load(path,
                            weights_only=True, map_location="cpu")
    chars = checkpoint["chars"]
    model = constructor(len(chars))
    model.load_state_dict(checkpoint["state"])
    return model.eval(), chars

@lru_cache(maxsize=512)
@torch.inference_mode()
def decode(name, word):
    model, chars = load(name)
    return run(model, inputs([word], chars)).sigmoid().numpy()
