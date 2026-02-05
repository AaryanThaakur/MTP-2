import argparse
import os
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt

from data_setup import load_data, load_digital_mods
from utills import load_model, load_label_encoder


class CNNModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_block = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=1, out_channels=256, kernel_size=(1, 3), padding='same'),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Conv2d(in_channels=256, out_channels=80, kernel_size=(2, 3), padding='same'),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.AvgPool2d(kernel_size=(2, 2))
        )
        self.fc_layers = torch.nn.Sequential(
            torch.nn.Flatten(start_dim=1),
            torch.nn.Linear(5120, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 8)
        )

    def forward(self, x):
        return self.fc_layers(self.conv_block(x))


def evaluate(model, dataloader, device):
    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for xb, yb in dataloader:
            xb = xb.to(device)
            logits = model(xb)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            y_pred.extend(list(preds))
            y_true.extend(list(yb.numpy()))

    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, zero_division=0)
    return acc, cm, report


def plot_and_save_confusion(cm, labels, out_path):
    plt.figure(figsize=(8, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=90)
    plt.yticks(tick_marks, labels)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='Path to the RML pickle file')
    parser.add_argument('--model', default='cnn_models/cnnModel', help='Path to saved model state_dict')
    parser.add_argument('--encoder', default='label_encoders/cnnModel', help='Path to saved label encoder')
    parser.add_argument('--device', default=None, help='cuda or cpu; autodetect if omitted')
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--ratio', type=float, default=0.2)
    parser.add_argument('--out-dir', default='models_results', help='Where to save confusion image')
    args = parser.parse_args()

    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    print('Using device:', device)

    # load data and build test dataloader
    data = load_data(args.data)
    X_train, y_train, X_test, y_test, mods = load_digital_mods(data=data, ratio=args.ratio)

    X_test = X_test.reshape(-1, 1, 2, 128)

    # Load or build a LabelEncoder to convert mod labels (bytes) -> integer targets
    if os.path.exists(args.encoder):
        le = load_label_encoder(args.encoder)
    else:
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        le.fit(list(set(y_train[:, 0])))

    # transform labels using the label encoder
    y_test_enc = le.transform(y_test[:, 0]).astype(np.int64)

    test_tensor = torch.tensor(X_test, dtype=torch.float32)
    test_targets = torch.tensor(y_test_enc, dtype=torch.long)
    from torch.utils.data import TensorDataset, DataLoader
    test_ds = TensorDataset(test_tensor, test_targets)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # prepare readable label names for plotting
    labels = list(le.inverse_transform(range(len(le.classes_))))
    labels = [l.decode() if isinstance(l, bytes) else str(l) for l in labels]

    # build model and load weights
    model = CNNModel().to(device)
    load_model(model, args.model)

    acc, cm, report = evaluate(model, test_dl, device)

    print(f'Accuracy: {acc:.4f}')
    print('Classification Report:\n')
    print(report)

    os.makedirs(args.out_dir, exist_ok=True)
    out_img = os.path.join(args.out_dir, os.path.basename(args.model) + '_confusion.png')
    plot_and_save_confusion(cm, labels, out_img)
    print('Confusion matrix saved to', out_img)


if __name__ == '__main__':
    main()
