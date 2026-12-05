# Neuromorphic Space Imaging · N-MNIST

This experiment uses N-MNIST to explore how event-camera recordings can be turned into inputs for a handwritten-digit classifier. The notebook compares raw and denoised event frames, then trains a small convolutional neural network (CNN) to classify digits from 0 to 9.

Start with [N-MNIST_exp.ipynb](N-MNIST_exp.ipynb).

## From events to digits

1. **Load the events.** Tonic returns each recording as a sequence of pixel coordinates, timestamps in microseconds, and ON/OFF polarities. ON and OFF events represent increases and decreases in brightness. [N-MNIST dataset](https://www.garrickorchard.com/datasets/n-mnist)
2. **Denoise and bin.** The notebook applies a 10 ms spatiotemporal filter to remove isolated events, then accumulates events into three time bins. It plots the difference between the two polarity channels before and after filtering. [Tonic N-MNIST tutorial](https://tonic.readthedocs.io/en/main/getting_started/nmnist.html)
3. **Classify.** Each sample starts as a `3 × 2 × 34 × 34` tensor. The CNN keeps the three time bins and two polarities as six input channels. Two convolution-and-pooling stages feed a classifier with ten outputs.

## Run the notebook

The notebook uses Python 3.13. From the repository root on macOS or Linux, create an environment and launch JupyterLab.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab tonic matplotlib numpy torch torchvision pytorch-lightning 'rich[jupyter]'
jupyter lab N-MNIST_exp.ipynb
```

Run the cells from top to bottom. Tonic downloads the original dataset splits on first use, then the notebook selects the smaller experimental subsets. The first cell uses `../tutorials/data`, while the training setup uses `./data`. Set the first cell's `save_to` to `./data` to reuse one download location.

You can run through the event plots and CNN model summary before starting training in the final cell.

## Training and evaluation

| Split | Samples |
| --- | ---: |
| Training | 10,000 |
| Validation | 2,000 |
| Test | 5,000 |

The training loader uses batches of 32. The CNN uses Adam and cross-entropy loss, and PyTorch Lightning is configured for up to 30 epochs on one device. The notebook selects CUDA when available and lets Lightning choose the device otherwise. Checkpoints are ranked by training loss.

The saved notebook contains preprocessing plots and a model summary. Its recorded training run was interrupted. After a successful fit, run the following in a new cell to measure test loss on the held-out subset. [PyTorch Lightning evaluation docs](https://lightning.ai/docs/pytorch/stable/reference/common/evaluation_intermediate)

```python
trainer.test(model=model, datamodule=data_module, ckpt_path="best")
```

## Dataset credit

N-MNIST was introduced by Garrick Orchard, Ajinkya Jayawant, Gregory K. Cohen, and Nitish Thakor in *Converting Static Image Datasets to Spiking Neuromorphic Datasets Using Saccades* (2015). [Read the paper](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2015.00437/full)
