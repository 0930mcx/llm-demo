import os, argparse, yaml, csv, math
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt

from utils import WarmupCosine
from data import build_lm_dataloaders
from model import TransformerLM


def set_seed(seed: int):
    import random, numpy as np, torch
    random.seed(seed);
    np.random.seed(seed);
    torch.manual_seed(seed);
    torch.cuda.manual_seed_all(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_curves(logpath, save_png):
    steps, tr, va, ppl = [], [], [], []
    with open(logpath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            steps.append(int(row["step"]))
            tr.append(float(row["train_loss"]))
            va.append(float(row["valid_loss"]))
            if "valid_ppl" in row:
                ppl.append(float(row["valid_ppl"]))

    # Create two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    # First subplot: loss curves
    ax1.plot(steps, tr, label="Train Loss", color='blue', linewidth=2)
    ax1.plot(steps, va, label="Valid Loss", color='red', linewidth=2)
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_title("Training and Validation Loss")

    # Second subplot: perplexity curve
    if ppl:
        ax2.plot(steps, ppl, label="Valid Perplexity", color='green', linewidth=2)
        ax2.set_xlabel("Step")
        ax2.set_ylabel("Perplexity")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_title("Validation Perplexity")

    plt.tight_layout()
    plt.savefig(save_png, dpi=300, bbox_inches='tight')
    plt.close()


def calculate_perplexity(model, valid_loader, device, task="lm", criterion=None):
    """Calculate perplexity on validation set"""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in valid_loader:
            if task == "lm":
                x, y, lengths = batch
                x, y, lengths = x.to(device), y.to(device), lengths.to(device)
                logits = model(x, lengths=lengths)
                loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
                batch_tokens = (y != 0).sum().item()  # Count non-padding tokens
            else:
                src, tgt, src_lens, tgt_lens = batch
                src, tgt, src_lens, tgt_lens = src.to(device), tgt.to(device), src_lens.to(device), tgt_lens.to(device)
                inp = tgt[:, :-1]
                tgt_y = tgt[:, 1:]
                logits = model(src, inp, src_lengths=src_lens, tgt_lengths=(tgt_lens - 1).clamp(min=1))
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_y.reshape(-1))
                batch_tokens = (tgt_y != 0).sum().item()

            total_loss += loss.item() * batch_tokens
            total_tokens += batch_tokens

    if total_tokens == 0:
        return float('inf')

    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    return perplexity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--task", type=str, choices=["lm", "seq2seq"], default="lm") #seq2eq并未实现
    parser.add_argument("--dataset", type=str, default="tiny_shakespeare")
    parser.add_argument("--src_lang", type=str, default="en")
    parser.add_argument("--tgt_lang", type=str, default="de")
    parser.add_argument("--pos_enc", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    save_dir = cfg.get("save_dir", "results")
    os.makedirs(save_dir, exist_ok=True)

    seq_len = cfg["data"]["seq_len"]
    batch_size = cfg["train"]["batch_size"]
    num_workers = cfg["data"]["num_workers"]


    train_loader, valid_loader, tok = build_lm_dataloaders(args.dataset, seq_len, batch_size, num_workers)
    vocab_size = tok.vocab_size
    model = TransformerLM(
        vocab_size=vocab_size,
        d_model=cfg["model"]["d_model"],
        nhead=cfg["model"]["nhead"],
        num_layers=cfg["model"]["num_decoder_layers"],
        dim_ff=cfg["model"]["dim_feedforward"],
        dropout=cfg["model"]["dropout"],
        max_len=cfg["model"]["max_len"],
        use_pos_enc=(args.pos_enc or cfg["flags"]["pos_enc"]),
        skip_connection=cfg["flags"]["skip_connection"],
        multi_head=cfg["flags"]["multi_head"],
        LN=cfg["flags"]["LN"],
    ).to(device)

    print(f"Model params: {count_params(model) / 1e6:.2f}M, vocab={vocab_size}")

    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], betas=tuple(cfg["train"]["betas"]),
                            weight_decay=cfg["train"]["weight_decay"])

    total_steps = (args.epochs or cfg["train"]["epochs"]) * (len(train_loader))
    scheduler = WarmupCosine(optimizer, warmup_steps=cfg["train"]["warmup_steps"], total_steps=total_steps, min_lr=0.0)

    scaler = torch.cuda.amp.GradScaler(enabled=cfg["flags"]["amp"] and device.type == "cuda")

    # Update CSV header to include perplexity
    log_csv = os.path.join(save_dir, "log.csv")
    with open(log_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "valid_loss", "valid_ppl"])
        writer.writeheader()

    best_val = float("inf")
    best_ppl = float("inf")
    global_step = 0
    epochs = args.epochs or cfg["train"]["epochs"]

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
            optimizer.zero_grad(set_to_none=True)
            if args.task == "lm":
                x, y, lengths = batch
                x, y, lengths = x.to(device), y.to(device), lengths.to(device)
                with torch.cuda.amp.autocast(enabled=cfg["flags"]["amp"] and device.type == "cuda"):
                    logits = model(x, lengths=lengths)
                    loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
            else:
                src, tgt, src_lens, tgt_lens = batch
                src, tgt, src_lens, tgt_lens = src.to(device), tgt.to(device), src_lens.to(device), tgt_lens.to(device)
                inp = tgt[:, :-1]
                tgt_y = tgt[:, 1:]
                with torch.cuda.amp.autocast(enabled=cfg["flags"]["amp"] and device.type == "cuda"):
                    logits = model(src, inp, src_lengths=src_lens, tgt_lengths=(tgt_lens - 1).clamp(min=1))
                    loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_y.reshape(-1))

            scaler.scale(loss).backward()
            if cfg["train"]["grad_clip"] is not None and cfg["train"]["grad_clip"] > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running += loss.item()
            global_step += 1

            # Logging and validation
            if global_step % cfg["train"]["log_interval"] == 0:
                model.eval()
                with torch.no_grad():
                    val_losses = []
                    for vb in valid_loader:
                        if args.task == "lm":
                            x, y, lengths = vb
                            x, y, lengths = x.to(device), y.to(device), lengths.to(device)
                            logits = model(x, lengths=lengths)
                            vloss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
                        else:
                            src, tgt, src_lens, tgt_lens = vb
                            src, tgt, src_lens, tgt_lens = src.to(device), tgt.to(device), src_lens.to(
                                device), tgt_lens.to(device)
                            inp = tgt[:, :-1]
                            tgt_y = tgt[:, 1:]
                            logits = model(src, inp, src_lengths=src_lens, tgt_lengths=(tgt_lens - 1).clamp(min=1))
                            vloss = criterion(logits.reshape(-1, logits.size(-1)), tgt_y.reshape(-1))
                        val_losses.append(vloss.item())

                    mean_tr = running / cfg["train"]["log_interval"]
                    mean_va = sum(val_losses) / len(val_losses)

                    # Calculate perplexity
                    current_ppl = calculate_perplexity(model, valid_loader, device, args.task, criterion)

                # Log to CSV with perplexity
                with open(log_csv, "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "valid_loss", "valid_ppl"])
                    writer.writerow({
                        "step": global_step,
                        "train_loss": mean_tr,
                        "valid_loss": mean_va,
                        "valid_ppl": current_ppl
                    })

                # Save best model based on validation loss
                if mean_va < best_val:
                    best_val = mean_va
                    best_ppl = current_ppl
                    torch.save({
                        "model": model.state_dict(),
                        "cfg": cfg,
                        "tok": tok.stoi if hasattr(tok, "stoi") else None,
                        "best_loss": best_val,
                        "best_ppl": best_ppl,
                        "global_step": global_step
                    }, os.path.join(save_dir, "ckpt_best.pt"))
                    print(f"New best model saved at step {global_step}: Loss={best_val:.4f}, PPL={best_ppl:.2f}")

                # Always save latest model
                torch.save({
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "global_step": global_step,
                    "current_loss": mean_va,
                    "current_ppl": current_ppl
                }, os.path.join(save_dir, "ckpt_last.pt"))

                print(f"Step {global_step}: Train Loss = {mean_tr:.4f}, "
                      f"Valid Loss = {mean_va:.4f}, Valid PPL = {current_ppl:.2f}")

                running = 0.0
                model.train()

    # Final evaluation and plotting
    try:
        save_curves(log_csv, os.path.join(save_dir, "training_curves.png"))

        # Load best model for final evaluation
        checkpoint = torch.load(os.path.join(save_dir, "ckpt_best.pt"))
        model.load_state_dict(checkpoint["model"])

        # Calculate final perplexity on validation set
        final_ppl = calculate_perplexity(model, valid_loader, device, args.task, criterion)

        print(f"\n=== Training Completed ===")
        print(f"Best validation loss: {best_val:.4f}")
        print(f"Best validation perplexity: {best_ppl:.2f}")
        print(f"Final validation perplexity: {final_ppl:.2f}")
        print(f"Total training steps: {global_step}")
        print(f"Results saved to: {save_dir}")

        # Save final results to a text file
        with open(os.path.join(save_dir, "final_results.txt"), "w") as f:
            f.write(f"Best validation loss: {best_val:.4f}\n")
            f.write(f"Best validation perplexity: {best_ppl:.2f}\n")
            f.write(f"Final validation perplexity: {final_ppl:.2f}\n")
            f.write(f"Total training steps: {global_step}\n")
            f.write(f"Model parameters: {count_params(model) / 1e6:.2f}M\n")
            f.write(f"Vocabulary size: {vocab_size}\n")

    except Exception as e:
        print(f"Final evaluation failed: {e}")


if __name__ == "__main__":
    main()