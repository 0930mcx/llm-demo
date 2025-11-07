from typing import List, Tuple
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
import  os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
class CharTokenizer:
    def __init__(self, text: str):
        chars = sorted(list(set(text)))
        self.stoi = {ch: i+4 for i, ch in enumerate(chars)}  # 0..3 reserved
        self.itos = {i+4: ch for i, ch in enumerate(chars)}
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.unk_id = 3

    @property
    def vocab_size(self):
        return len(self.stoi) + 4

    def encode(self, s: str) -> List[int]:
        return [self.bos_id] + [self.stoi.get(ch, self.unk_id) for ch in s] + [self.eos_id]

    def decode(self, ids: List[int]) -> str:
        out = []
        for i in ids:
            if i in (self.pad_id, self.bos_id, self.eos_id):
                continue
            out.append(self.itos.get(i, ""))
        return "".join(out)

class LMSequenceDataset(Dataset):
    def __init__(self, ids: List[int], seq_len: int):
        super().__init__()
        self.ids = torch.tensor(ids, dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self):
        return max(1, (len(self.ids) - 1) // self.seq_len)

    def __getitem__(self, idx):
        i = idx * self.seq_len
        x = self.ids[i: i + self.seq_len]
        y = self.ids[i+1: i + self.seq_len + 1]
        if len(y) < len(x):
            pad = torch.full((len(x) - len(y),), fill_value=0, dtype=torch.long)
            y = torch.cat([y, pad], dim=0)
        return x, y, torch.tensor(len(x), dtype=torch.long)

def collate_lm(batch):
    xs, ys, lens = zip(*batch)
    xs = torch.stack(xs, dim=0)
    ys = torch.stack(ys, dim=0)
    lens = torch.stack(lens, dim=0)
    return xs, ys, lens

def load_tiny_shakespeare(seq_len: int):
    try:
        ds = load_dataset("karpathy/tiny_shakespeare")
        text = ds["train"][0]["text"]
        print(len(text))

    except Exception:
        text = (
            "From fairest creatures we desire increase,\n"
            "That thereby beauty's rose might never die,\n"
            "But as the riper should by time decease,\n"
            "His tender heir might bear his memory:\n"
        ) * 200
    n = int(0.9 * len(text))

    train_text, valid_text = text[:n], text[n:]
    tok = CharTokenizer(train_text + valid_text)
    train_ids = tok.encode(train_text)
    valid_ids = tok.encode(valid_text)
    return LMSequenceDataset(train_ids, seq_len), LMSequenceDataset(valid_ids, seq_len), tok

def load_wikitext2(seq_len: int):
    ds = load_dataset("wikitext", "wikitext-2-raw-v1")
    text_train = "\n\n".join(ds["train"]["text"])
    text_valid = "\n\n".join(ds["validation"]["text"])
    tok = CharTokenizer(text_train + text_valid)
    train_ids = tok.encode(text_train)
    valid_ids = tok.encode(text_valid)
    return LMSequenceDataset(train_ids, seq_len), LMSequenceDataset(valid_ids, seq_len), tok

def build_lm_dataloaders(dataset_name: str, seq_len: int, batch_size: int, num_workers: int):
    name = dataset_name.lower()
    if name in ["tiny_shakespeare", "tiny-shakespeare", "shakespeare"]:
        tr, va, tok = load_tiny_shakespeare(seq_len)
    elif name in ["wikitext2", "wikitext-2", "wikitext"]:
        tr, va, tok = load_wikitext2(seq_len)
    else:
        with open(dataset_name, "r", encoding="utf-8") as f:
            text = f.read()
        n = int(0.9 * len(text))
        train_text, valid_text = text[:n], text[n:]
        tok = CharTokenizer(train_text + valid_text)
        tr = LMSequenceDataset(tok.encode(train_text), seq_len)
        va = LMSequenceDataset(tok.encode(valid_text), seq_len)

    train_loader = DataLoader(tr, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate_lm)
    valid_loader = DataLoader(va, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_lm)
    return train_loader, valid_loader, tok

