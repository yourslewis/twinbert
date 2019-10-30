import matplotlib.pyplot as plt
import numpy as np
def plot_history(histories, plot_type = 'precision', skip_front = 0):
    history = {'val_metric':[x['val_metric'] for x in histories], 'train_metric':[x['train_metric'] for x in histories]}

    history['val_metric'] = np.mean(history['val_metric'], axis = 0)[skip_front:]
    history['train_metric'] = np.mean(history['train_metric'], axis = 0)[skip_front:]

    epochs = range(1, len(history['val_metric']) + 1)
    plt.plot(epochs, history['train_metric'], 'bo', label = 'training ' + plot_type)     
    plt.plot(epochs, history['val_metric'], 'b', label = 'validation ' + plot_type)
    plt.title(plot_type + ': train vs. validation')
    plt.xlabel('epochs')
    plt.ylabel(plot_type)
    plt.legend()

    plt.show()
    return