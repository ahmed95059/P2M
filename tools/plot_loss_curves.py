import argparse
import csv
from pathlib import Path


def _read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description="Plot train/validation loss curves from CSV logs.")
    parser.add_argument("--train_csv", required=True, help="Path to train_log.csv")
    parser.add_argument("--val_csv", required=True, help="Path to val_log.csv")
    parser.add_argument("--out_dir", required=True, help="Output directory for SVG plots")
    parser.add_argument("--train_col", default="loss", help="Column name for training loss")
    parser.add_argument("--val_col", default="val_loss", help="Column name for validation loss")
    parser.add_argument("--title_prefix", default="Training", help="Prefix used in chart titles")
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "matplotlib is not installed in this Python environment. "
            "Install it with `py -3 -m pip install matplotlib`."
        ) from exc

    train_csv = Path(args.train_csv)
    val_csv = Path(args.val_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = _read_csv(train_csv)
    val_rows = _read_csv(val_csv)

    train_epochs = [int(r["epoch"]) for r in train_rows]
    val_epochs = [int(r["epoch"]) for r in val_rows]
    train_loss = [float(r[args.train_col]) for r in train_rows]
    val_loss = [float(r[args.val_col]) for r in val_rows]

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(train_epochs, train_loss, marker="o", linewidth=2.2, color="#1f77b4")
    ax.set_title(f"{args.title_prefix} - Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(args.train_col)
    fig.tight_layout()
    fig.savefig(out_dir / "curve_train_loss.svg", format="svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(val_epochs, val_loss, marker="o", linewidth=2.2, color="#d62728")
    ax.set_title(f"{args.title_prefix} - Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(args.val_col)
    fig.tight_layout()
    fig.savefig(out_dir / "curve_val_loss.svg", format="svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.plot(train_epochs, train_loss, marker="o", linewidth=2.2, color="#1f77b4", label="train")
    ax.plot(val_epochs, val_loss, marker="s", linewidth=2.2, color="#d62728", label="val")
    ax.set_title(f"{args.title_prefix} - Train vs Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "curve_train_val_loss.svg", format="svg")
    plt.close(fig)

    print(out_dir / "curve_train_loss.svg")
    print(out_dir / "curve_val_loss.svg")
    print(out_dir / "curve_train_val_loss.svg")


if __name__ == "__main__":
    main()
