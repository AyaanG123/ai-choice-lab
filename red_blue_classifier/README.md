# Red Blue Classifier

This project trains a simple PyTorch AI model to tell whether an image is mostly red or mostly blue.

## Folder Structure

```text
red_blue_classifier/
├── dataset/
│   ├── 0_red/
│   │   ├── red1.jpg
│   │   └── ...
│   └── 1_blue/
│       ├── blue1.jpg
│       └── ...
├── train_model.py
├── test_model.py
├── test_red.jpg
├── test_blue.jpg
├── requirements.txt
└── README.md
```

## Why are the folders named `0_red` and `1_blue`?

PyTorch gives each folder a number based on its name. Naming the folders this way makes sure that:

- Red = 0
- Blue = 1

## Setup

Open a terminal inside this folder and run:

```bash
python -m venv venv
```

Activate the virtual environment.

### Windows

```bash
venv\Scripts\activate
```

### Mac/Linux

```bash
source venv/bin/activate
```

Install the needed packages:

```bash
pip install -r requirements.txt
```

## Train the AI

Run:

```bash
python train_model.py
```

This creates a file called:

```text
red_blue_model.pth
```

That file stores the trained AI model.

## Test the AI

To test the blue image:

```bash
python test_model.py test_blue.jpg
```

To test the red image:

```bash
python test_model.py test_red.jpg
```

You can also add your own image into the folder and run:

```bash
python test_model.py your_image_name.jpg
```

## What the model does

The model looks at an image, resizes it to 64 by 64 pixels, turns it into numbers, and sends it through a small neural network. The output is a number between 0 and 1.

- Closer to 0 means RED
- Closer to 1 means BLUE
