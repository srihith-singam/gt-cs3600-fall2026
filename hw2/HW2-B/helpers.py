import numpy as np
import matplotlib.pyplot as plt
from IPython import display


def plot_loss(
    accuracy_values: list[float],
    accuracy_values_2: list[float],
    loss_values: list[float],
    loss_values_2: list[float] = None,
    dynamic: bool = False,
    eval_interval: int = 1,
):
    """
    Plots training and validation loss over epochs, aligning validation loss based on eval_interval.

    Parameters:
    - loss_values (list[float]): List of training loss values to plot.
    - loss_values_2 (list[float], optional): List of validation loss values to plot.
    - dynamic (bool): If True, updates the plot dynamically.
    - eval_interval (int): Interval at which validation loss is evaluated.
    """
    # Generate epochs for training loss
    epochs1 = np.arange(len(loss_values))
    loss_values = np.array(loss_values)
    accuracy_values = np.array(accuracy_values)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Initialize plot for losses
    ax1.plot(epochs1, loss_values, color="b", label="Training Loss")
    ax1.fill_between(epochs1, loss_values, color="b", alpha=0.1)

    # Generate epochs for validation loss, aligned with eval_interval
    if loss_values_2 is not None:
        epochs2 = np.arange(0, len(loss_values_2) * eval_interval, eval_interval)
        loss_values_2 = np.array(loss_values_2)
        ax1.plot(epochs2, loss_values_2, color="r", label="Validation Loss")
        ax1.fill_between(epochs2, loss_values_2, color="r", alpha=0.1)

    # Set y-axis limits based on both loss arrays
    all_losses = (
        np.concatenate([loss_values, loss_values_2])
        if loss_values_2 is not None
        else loss_values
    )
    ax1.set_ylim(
        min(all_losses) - min(all_losses) * 0.05,
        max(all_losses) + max(all_losses) * 0.05,
    )

    # Initialize plot for accuracy
    ax2.plot(epochs1, accuracy_values, color="b", label="Training Accuracy")
    ax2.fill_between(epochs1, accuracy_values, color="b", alpha=0.1)

    # Generate epochs for validation loss, aligned with eval_interval
    if accuracy_values_2 is not None:
        epochs2 = np.arange(0, len(accuracy_values_2) * eval_interval, eval_interval)
        accuracy_values_2 = np.array(accuracy_values_2)
        ax2.plot(epochs2, accuracy_values_2, color="r", label="Validation Accuracy")
        ax2.fill_between(epochs2, accuracy_values_2, color="r", alpha=0.1)

    # Set y-axis limits based on both loss arrays
    all_accuracies = (
        np.concatenate([accuracy_values, accuracy_values_2])
        if accuracy_values_2 is not None
        else accuracy_values
    )
    ax2.set_ylim(
        min(all_accuracies) - min(all_accuracies) * 0.05,
        max(all_accuracies) + max(all_accuracies) * 0.05,
    )

    # Formatting
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training and Validation Loss")
    ax1.legend()

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Training and Validation Accuracy")
    ax2.legend()
    plt.show()
    plt.pause(0.5)  # for live updating

    # For dynamic display in Jupyter Notebook
    display.display(plt.gcf())
    if dynamic:
        display.clear_output(wait=True)
