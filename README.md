# Fully Connected Neural Networks: Tabular Data, MNIST & Vanishing Gradients

A three-part study of fully connected networks (FCNNs) from a tabular classification task through to diagnosing and fixing vanishing gradients in deep networks.

## Contents

`2503373_Assignment1_Code.ipynb` covers:

- **Part 1 — Adult Census (tabular):** builds and trains a 3-layer FCNN on the UCI Adult Census dataset, comparing raw vs. scaled feature preprocessing.
- **Part 2 — MNIST weight visualization & the flattening experiment:** trains an FCNN on MNIST, visualizes learned first-layer weights, and tests what happens when pixels are randomly (but consistently) shuffled — showing FCNNs are indifferent to spatial structure since they only see a flat vector.
- **Part 3 — Vanishing gradients on Tiny-ImageNet-10:** builds an 8+ layer deep FCNN, demonstrates the vanishing gradient problem, and runs an ablation study of modern fixes (e.g. better initialization, normalization, activation choice).

`Report.pdf` contains the full write-up with plots and analysis.

## Why it's interesting

The "flattening experiment" in Part 2 is a clean, intuitive proof of why FCNNs are spatially blind: since the network sees a fixed-order vector of pixel values, shuffling every image with the same fixed permutation doesn't change what an FCNN can learn — it only breaks visual interpretability for humans, not the model's ability to classify.

## Stack
PyTorch, torchvision, NumPy, pandas, matplotlib, seaborn, PIL

## Notes
Datasets (Adult Census `adult.names`, MNIST CSV, Tiny-ImageNet-10) are loaded at runtime and not included in this repo. Notebook ran end-to-end with no errors; outputs are saved in the `.ipynb`.
