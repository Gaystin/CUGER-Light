import time, os
import gc
import torch
import numpy as np
import pandas as pd
import torch.nn.functional as F
from datetime import datetime
from monitors.get_memory import get_cpu_memory_mb, get_gpu_memory_mb


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    loss_fn,
    device,
    num_epochs=100,
    save_dir=None,
    log_prefix="training"
):
    save_path = f"{save_dir}/model.pth"

    train_loss_history = []
    val_loss_history = []
    epoch_records = []
    memory_records = []

    best_val_loss = float("inf")
    model_saved = False

    train_start_time = time.time()

    for epoch in range(num_epochs):
        # ================= TRAIN =================
        model.train()
        total_loss = 0.0

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        epoch_start = time.time()

        for batch in train_loader:
            batch = batch.to(device)

            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            loss = loss_fn(out.view(-1), batch.y.view(-1))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * batch.num_graphs

        avg_train_loss = total_loss / len(train_loader.dataset)
        train_loss_history.append(avg_train_loss)

        # ================= VALIDATION =================
        model.eval()
        val_loss = 0.0
        val_start = time.time()

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                val_loss += loss_fn(out.view(-1), batch.y.view(-1)).item() * batch.num_graphs

        avg_val_loss = val_loss / len(val_loader.dataset)
        val_loss_history.append(avg_val_loss)
        scheduler.step(avg_val_loss)

        val_end = time.time()
        epoch_end = time.time()

        # ================= MEMORY =================
        gc.collect()
        cpu_mb = get_cpu_memory_mb()
        gpu_stats = get_gpu_memory_mb(device)

        memory_records.append({
            "epoch": epoch + 1,
            "cpu_rss_mb": cpu_mb,
            "gpu_allocated_mb": gpu_stats["allocated_mb"] if gpu_stats else None,
            "gpu_reserved_mb": gpu_stats["reserved_mb"] if gpu_stats else None,
            "gpu_peak_mb": gpu_stats["peak_mb"] if gpu_stats else None,
        })

        # ================= LOG =================
        epoch_records.append({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "epoch_duration": epoch_end - epoch_start,
            "val_duration": val_end - val_start,
        })

        # ================= CHECKPOINT =================
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), save_path)
            model_saved = True

        print(
            f"\rEpoch {epoch+1:03d} | Train: {avg_train_loss:.6f} | Val: {avg_val_loss:.6f}",
            end="", 
            flush=True
        )

    if not model_saved:
        torch.save(model.state_dict(), save_path)

    total_time = time.time() - train_start_time
    print(f"\nTotal Training Time: {total_time:.2f}s")

    # ================= SAVE LOGS =================
    time_tag = datetime.now().strftime("%H%M%S")

    pd.DataFrame(epoch_records).to_csv(
        f"{save_dir}/{log_prefix}_log_{time_tag}.csv", index=False
    )

    if save_path is not None:
        pd.DataFrame(memory_records).to_csv(
            f"{save_dir}/{log_prefix}_memory_{time_tag}.csv", index=False
        )

    return save_path


def test_model(
    model,
    test_loader,
    scaler,
    device,
    model_path,
    save_prefix="test"
):
    model.load_state_dict(torch.load(model_path))
    model.eval()

    test_loss = 0.0
    predictions = []
    ground_truth = []

    loss_fn = torch.nn.HuberLoss(delta=1.0).to(device)

    test_start = time.time()

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)

            test_loss += loss_fn(
                out.view(-1), batch.y.view(-1)
            ).item() * batch.num_graphs

            predictions.append(out.view(-1, 1).cpu())
            ground_truth.append(batch.y.view(-1, 1).cpu())

    test_time = time.time() - test_start

    predictions = torch.cat(predictions).numpy()
    ground_truth = torch.cat(ground_truth).numpy()

    pred_inv = scaler.inverse_transform(predictions).flatten()
    gt_inv = scaler.inverse_transform(ground_truth).flatten()

    mse = F.mse_loss(
        torch.tensor(pred_inv), torch.tensor(gt_inv)
    ).item()
    mae = F.l1_loss(
        torch.tensor(pred_inv), torch.tensor(gt_inv)
    ).item()
    r2 = np.corrcoef(gt_inv, pred_inv)[0, 1] ** 2

    print(f"\nTest Time: {test_time:.2f}s")
    print(f"MSE: {mse:.6f}")
    print(f"MAE: {mae:.6f}")
    print(f"R2:  {r2:.4f}")

    return {
        "mse": mse,
        "mae": mae,
        "r2": r2
    }
