import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

from data_setup import load_data, load_digital_mods
from train_functions import train
from utills import save_model, save_label_encoder, save_metrics, set_seed


# ============================================================
# CNN + BiLSTM MODEL
# ============================================================

class CNNModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.conv1 = nn.Conv1d(2, 256, 3, padding=1)
        self.bn1   = nn.BatchNorm1d(256)

        self.conv2 = nn.Conv1d(256, 80, 3, padding=1)
        self.bn2   = nn.BatchNorm1d(80)

        self.dropout = nn.Dropout(0.5)

        self.lstm = nn.LSTM(
            input_size=80,
            hidden_size=128,
            batch_first=True,
            bidirectional=True
        )

        self.fc1 = nn.Linear(256 * 128, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):

        if self.training:
            x = x + 0.01 * torch.randn_like(x)

        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.dropout(x)

        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)

        x = x.permute(0, 2, 1)   # (B,128,80)

        x, _ = self.lstm(x)

        x = x.contiguous().view(x.size(0), -1)

        x = torch.relu(self.fc1(x))
        x = self.fc2(x)

        return x


# ============================================================
# DATA LOADERS
# ============================================================

def build_dataloaders(data_path, ratio, batch_size):

    data = load_data(data_path)
    X_train, y_train, X_test, y_test, mods = load_digital_mods(
        data=data, ratio=ratio
    )

    label_encoder = LabelEncoder()
    label_encoder.fit(list(set(y_train[:, 0])))
    num_classes = len(label_encoder.classes_)

    X_train = X_train.reshape(-1, 2, 128)
    X_test  = X_test.reshape(-1, 2, 128)

    X_train = X_train / np.max(np.abs(X_train))
    X_test  = X_test  / np.max(np.abs(X_test))

    y_train_enc = label_encoder.transform(y_train[:, 0]).astype(np.int64)
    y_test_enc  = label_encoder.transform(y_test[:, 0]).astype(np.int64)

    train_tensor = torch.tensor(X_train, dtype=torch.float32)
    test_tensor  = torch.tensor(X_test, dtype=torch.float32)
    train_targets = torch.tensor(y_train_enc)
    test_targets  = torch.tensor(y_test_enc)

    train_ds = TensorDataset(train_tensor, train_targets)
    test_ds  = TensorDataset(test_tensor, test_targets)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_dl  = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_dl, test_dl, label_encoder, num_classes


# ============================================================
# CPU SNR EVALUATION
# ============================================================

def evaluate_snr_accuracy(model, data_path, label_encoder):

    data = load_data(data_path)
    snrs = sorted(list(set([k[1] for k in data.keys()])))
    snr_acc = {}

    model_cpu = model.to("cpu")
    model_cpu.eval()

    for snr in snrs:

        X = []
        y = []

        for (mod, s), signals in data.items():
            if s == snr and mod in label_encoder.classes_:
                X.append(signals)
                y += list(label_encoder.transform([mod])) * signals.shape[0]

        X = np.vstack(X)
        X = X.reshape(-1, 2, 128)
        X = X / np.max(np.abs(X))
        X = torch.tensor(X, dtype=torch.float32)

        preds_all = []
        batch_size = 256

        with torch.no_grad():
            for i in range(0, X.shape[0], batch_size):
                xb = X[i:i+batch_size]
                out = model_cpu(xb)
                out = torch.argmax(out, dim=1)
                preds_all.append(out)

        preds = torch.cat(preds_all).numpy()
        acc = accuracy_score(y, preds)
        snr_acc[snr] = acc

        if snr == 18:
            print(f"\n✅ Accuracy at SNR = 18 dB : {acc*100:.2f}%")

    model.to("cuda")   # move back

    return snr_acc


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--ratio", type=float, default=0.2)
    parser.add_argument("--save-prefix", default="cnn_bilstm")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    set_seed()

    device = args.device if args.device else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    train_dl, test_dl, label_encoder, num_classes = build_dataloaders(
        args.data, args.ratio, args.batch_size
    )

    model = CNNModel(num_classes).to(device)
    model.initialize_weights()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=3e-4)

    results = train(
        model=model,
        train_dataloader=train_dl,
        test_dataloader=test_dl,
        optimizer=optimizer,
        criterion=criterion,
        epochs=args.epochs,
        device=device
    )

    # -------- CPU SNR Evaluation --------
    snr_acc = evaluate_snr_accuracy(model, args.data, label_encoder)

    snrs = list(snr_acc.keys())
    accs = [snr_acc[s] * 100 for s in snrs]

    plt.figure()
    plt.plot(snrs, accs, marker='o')
    plt.xlabel("SNR (dB)")
    plt.ylabel("Accuracy (%)")
    plt.title("CNN + BiLSTM Accuracy vs SNR")
    plt.grid(True)
    plt.savefig("accuracy_vs_snr.png")
    plt.show()

    # -------- Save --------
    os.makedirs("cnn_models", exist_ok=True)
    os.makedirs("label_encoders", exist_ok=True)
    os.makedirs("models_results", exist_ok=True)

    save_model(model, "cnn_models", args.save_prefix)
    save_label_encoder(label_encoder, "label_encoders", args.save_prefix)
    save_metrics(results, "models_results", args.save_prefix)

    print("Training complete.")


if __name__ == "__main__":
    main()
