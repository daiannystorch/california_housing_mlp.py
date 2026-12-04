"""
Previsão de valores de imóveis com Perceptron Multicamadas (MLP) em PyTorch.
Dataset: California Housing (scikit-learn). Alvo em unidades de US$ 100.000.
"""

import argparse
import copy
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def parse_args():
    parser = argparse.ArgumentParser(description="MLP para regressão - California Housing")
    parser.add_argument("--epochs", type=int, default=200, help="máximo de épocas")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3, help="taxa de aprendizado")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, nargs="+", default=[128, 64, 32],
                        help="neurônios de cada camada oculta")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=20,
                        help="épocas sem melhora na validação antes de parar")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_data():
    dataset = fetch_california_housing(as_frame=True)
    return dataset.data, dataset.target, dataset.feature_names


def prepare_data(X, y, seed, batch_size):
    # 70% treino, 15% validação, 15% teste. Scalers ajustados só no treino.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X.values, y.values, test_size=0.30, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=seed
    )

    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))

    def to_tensors(X_, y_):
        X_t = torch.tensor(x_scaler.transform(X_), dtype=torch.float32)
        y_t = torch.tensor(y_scaler.transform(y_.reshape(-1, 1)), dtype=torch.float32)
        return X_t, y_t

    X_train_t, y_train_t = to_tensors(X_train, y_train)
    X_val_t, y_val_t = to_tensors(X_val, y_val)
    X_test_t, y_test_t = to_tensors(X_test, y_test)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True
    )

    return {
        "train_loader": train_loader,
        "val": (X_val_t, y_val_t),
        "test": (X_test_t, y_test_t),
        "raw_train": (X_train, y_train),
        "raw_test": (X_test, y_test),
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
    }


class MLP(nn.Module):
    """[Linear -> BatchNorm -> ReLU -> Dropout] x N -> Linear(1)"""

    def __init__(self, in_features, hidden_sizes, dropout=0.1):
        super().__init__()
        layers = []
        previous = in_features
        for size in hidden_sizes:
            layers += [
                nn.Linear(previous, size),
                nn.BatchNorm1d(size),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            previous = size
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def train_model(model, train_loader, val_data, device, epochs, lr, weight_decay, patience):
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(patience // 3, 1)
    )

    X_val, y_val = val_data[0].to(device), val_data[1].to(device)

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * X_batch.size(0)
        train_loss = running_loss / len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()

        scheduler.step(val_loss)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 10 == 0:
            current_lr = optimizer.param_groups[0]["lr"]
            print(f"Época {epoch:3d}/{epochs} | treino: {train_loss:.4f} | "
                  f"validação: {val_loss:.4f} | lr: {current_lr:.2e}")

        if epochs_without_improvement >= patience:
            print(f"Early stopping na época {epoch} (melhor validação: {best_val:.4f})")
            break

    model.load_state_dict(best_state)
    return history


def predict(model, X_tensor, y_scaler, device):
    model.eval()
    with torch.no_grad():
        preds_scaled = model(X_tensor.to(device)).cpu().numpy()
    return y_scaler.inverse_transform(preds_scaled).ravel()


def compute_metrics(y_true, y_pred):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R²": float(r2_score(y_true, y_pred)),
    }


def print_metrics(name, metrics):
    print(f"{name:<22} RMSE: {metrics['RMSE']:.4f} (≈ US$ {metrics['RMSE'] * 100_000:,.0f}) | "
          f"MAE: {metrics['MAE']:.4f} (≈ US$ {metrics['MAE'] * 100_000:,.0f}) | "
          f"R²: {metrics['R²']:.4f}")


def plot_results(history, y_true, y_pred):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(history["train_loss"], label="Treino")
    axes[0].plot(history["val_loss"], label="Validação")
    axes[0].set_title("Curva de aprendizado (MSE, dados padronizados)")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Perda")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].scatter(y_true, y_pred, s=8, alpha=0.4)
    limits = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[1].plot(limits, limits, "r--", label="Previsão perfeita")
    axes[1].set_title("Valor real vs. previsto (teste)")
    axes[1].set_xlabel("Valor real (US$ 100 mil)")
    axes[1].set_ylabel("Valor previsto (US$ 100 mil)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("resultados.png", dpi=150)
    plt.close(fig)
    print("Gráficos salvos em 'resultados.png'")


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"Dispositivo: {device}")

    X, y, feature_names = load_data()
    print(f"Dataset: {X.shape[0]} amostras, {X.shape[1]} atributos: {list(feature_names)}")
    print(f"Valores ausentes: {int(X.isna().sum().sum())}")

    data = prepare_data(X, y, seed=args.seed, batch_size=args.batch_size)
    print(f"Treino: {len(data['train_loader'].dataset)} | "
          f"Validação: {len(data['val'][0])} | Teste: {len(data['test'][0])}\n")

    model = MLP(X.shape[1], args.hidden, args.dropout).to(device)
    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parâmetros treináveis: {total_params:,}\n")

    history = train_model(
        model, data["train_loader"], data["val"], device,
        epochs=args.epochs, lr=args.lr,
        weight_decay=args.weight_decay, patience=args.patience,
    )

    y_test_true = data["raw_test"][1]
    y_test_pred = predict(model, data["test"][0], data["y_scaler"], device)
    mlp_metrics = compute_metrics(y_test_true, y_test_pred)

    baseline = LinearRegression().fit(data["raw_train"][0], data["raw_train"][1])
    baseline_metrics = compute_metrics(y_test_true, baseline.predict(data["raw_test"][0]))

    print("\n=== Resultados no conjunto de teste ===")
    print_metrics("MLP (PyTorch)", mlp_metrics)
    print_metrics("Regressão Linear", baseline_metrics)
    print("\nObservação: o alvo do dataset é limitado em 5.0 (US$ 500 mil), "
          "o que impõe um teto às previsões e afeta o erro nas casas mais caras.")

    plot_results(history, y_test_true, y_test_pred)

    torch.save(
        {
            "model_state": model.state_dict(),
            "hidden_sizes": args.hidden,
            "dropout": args.dropout,
            "x_mean": data["x_scaler"].mean_,
            "x_scale": data["x_scaler"].scale_,
            "y_mean": data["y_scaler"].mean_,
            "y_scale": data["y_scaler"].scale_,
            "feature_names": list(feature_names),
        },
        "modelo_mlp.pt",
    )
    print("Modelo salvo em 'modelo_mlp.pt'")

    exemplo = X.iloc[[0]]
    exemplo_t = torch.tensor(data["x_scaler"].transform(exemplo.values), dtype=torch.float32)
    previsao = predict(model, exemplo_t, data["y_scaler"], device)[0]
    print(f"\nExemplo de previsão: US$ {previsao * 100_000:,.0f} "
          f"(valor real: US$ {y.iloc[0] * 100_000:,.0f})")


if __name__ == "__main__":
    main()
