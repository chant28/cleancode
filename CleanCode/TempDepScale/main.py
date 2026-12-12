
import torch

from generators.ar_gen import (
    generate_ar_data,
    create_windows,
)

from models.lstm import LSTMForecaster
from models.train import train_model, evaluate_model
from visualizers.plot import plot_series

for i in range(20):
    # 1. Generate independent AR series
    data = generate_ar_data(
        n_series=100,
        series_length=1000,
        coefficients=(0.5,),
        seed=42+i,
    )

    # 2. Split independent series BEFORE windowing
    train_data = data[:70]
    val_data = data[70:85]
    test_data = data[85:]

    # 3. Create forecasting windows
    X_train, y_train = create_windows(train_data)
    X_val, y_val = create_windows(val_data)
    X_test, y_test = create_windows(test_data)

    # 4. Convert to PyTorch tensors
    X_train = torch.from_numpy(X_train)
    y_train = torch.from_numpy(y_train)

    X_val = torch.from_numpy(X_val)
    y_val = torch.from_numpy(y_val)

    X_test = torch.from_numpy(X_test)
    y_test = torch.from_numpy(y_test)

    # 5. Initialize model
    model = LSTMForecaster(
        input_size=1,
        hidden_size=64,
        num_layers=2,
    )

    # 6. Train
    model, history = train_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        epochs=10,
    )

    # 7. Evaluate
    test_loss = evaluate_model(model, X_test, y_test)

    print("Training results:", history)
    print("Test MSE:", test_loss)
