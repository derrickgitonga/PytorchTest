# MNIST Digit Classifier (PyTorch)

A simple neural network built with **PyTorch** to classify handwritten digits from the [MNIST dataset](http://yann.lecun.com/exdb/mnist/).
This is a beginner-friendly project to help you get started with PyTorch on **CPU**.

---

## 🚀 Features

* Loads the MNIST dataset (60,000 training + 10,000 test images).
* Defines a **3-layer fully connected neural network**.
* Trains the model using **Adam optimizer** and **CrossEntropyLoss**.
* Evaluates test accuracy after training.
* Runs smoothly on CPU (no GPU required).

---

## 📦 Installation

Make sure you have **Python 3.8+** installed.
Then install dependencies:

```bash
pip install torch torchvision
```

---

## ▶️ Usage

1. Save the script as **mnist\_classifier.py**.
2. Run it from the command line:

```bash
python mnist_classifier.py
```

3. After training, you’ll see logs like:

```
Epoch 1, Loss: 0.2874
Epoch 2, Loss: 0.1945
Epoch 3, Loss: 0.1422
Test Accuracy: 92.65%
```

---

## 📂 Project Structure

```
mnist-classifier/
│── mnist_classifier.py   # Main training script
│── data/                 # MNIST dataset (auto-downloaded)
│── README.md             # Project documentation
```

---

## 🧠 Model Architecture

* Input: 28×28 pixel image (flattened to 784 features).
* Hidden Layer 1: 128 neurons, ReLU activation.
* Hidden Layer 2: 64 neurons, ReLU activation.
* Output Layer: 10 neurons (one for each digit 0–9).

---

## ✅ Expected Results

* Training for 3 epochs gives **\~90–93% accuracy** on the test set.
* More epochs and tuning can push accuracy above **97%**.

---

## 🔮 Next Steps

* Add **visualization of predictions** (matplotlib).
* Try **convolutional neural networks (CNNs)** for better accuracy.
* Experiment with different optimizers and learning rates.