# Keyword Spotting Without Neural Nets

**How far do 427 lines of Python get on Speech Commands?**

[Try it in your browser](https://swagshaw.github.io/kws-without-neural-nets/) · [Test results](results/test.json) · [中文说明](README.zh-CN.md)

This program recognises ten spoken words (yes, no, up, down, left, right, on, off, stop, go) and separates them from silence and from other words. It uses hand-written features and two closed-form solutions. Training and inference use no neural networks, gradient descent or pretrained features.

On the official 12-class test set of Speech Commands v2 its class-balanced accuracy is **95.96%**. The model file is 6.4 MB, and inference needs only NumPy.

[![Browser demo showing the recognised word, the 12 scores and the pictures behind them](docs/preview.jpg)](https://swagshaw.github.io/kws-without-neural-nets/)

## Quick start

```bash
git clone https://github.com/swagshaw/kws-without-neural-nets.git
cd kws-without-neural-nets
python -m pip install -r requirements.txt
python kws.py samples/stop.wav
```

```python
from kws import LABELS, KeywordSpotter, fit_length, read_wav

spotter = KeywordSpotter()
scores = spotter.scores(fit_length(read_wav("samples/stop.wav")))
print(LABELS[scores.argmax()])
```

The input is 16 kHz mono 16-bit audio. Shorter clips are padded to one second. From longer clips the loudest second is used. The scores are regression outputs and are not calibrated as probabilities.

## How it works

1. **Draw the sound.** A log-mel picture with 40 bands and 101 frames, normalised by the clip's own mean and spread.
2. **Line the word up.** One rule moves the energy centroid to the middle and goes half way towards a standard duration. In development, lining words up was the largest single gain.
3. **Measure edges.** Gradients in eight directions are pooled on two grids, as in classical computer vision. A rising or falling edge in this picture is a moving formant.
4. **Measure what follows what.** For six directions, the program counts which direction follows which, three cells away in time, in frequency or in both.
5. **Score.** The 8,036 numbers are projected to 340, and a degree-2 polynomial gives 12 scores. The projection comes from eigendecompositions. The polynomial weights come from one Cholesky solve.
6. **Check for background.** Speech rises and falls. When a clip's loudness stays flat, silence gets a bonus of 0.3.

[kws.py](kws.py) holds steps 1 to 6, [train.py](train.py) prepares the data and solves the model, and [benchmark.py](benchmark.py) scores it. Those three files have **427 lines**, including comments and blank lines. The web page and its worker add 271 more. The page runs the same `kws.py` in a Web Worker using [Pyodide](https://pyodide.org). Audio stays on your device.

## Results

| Set | Clips | Balanced accuracy | 95% interval | Plain accuracy |
| :--- | ---: | ---: | ---: | ---: |
| Validation | 10,351 | 95.69 | 95.14 to 96.21 | 93.58 |
| Official test set | 4,890 | **95.96** | 95.39 to 96.49 | 95.97 |

Test recall by class, in percent:

| yes | no | up | down | left | right | on | off | stop | go | silence | unknown |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 98.3 | 96.3 | 96.2 | 93.1 | 97.3 | 96.7 | 94.4 | 96.5 | 98.5 | 92.5 | 99.8 | 91.7 |

One clip takes about 3.8 ms on one core of an Apple silicon Mac and about 8 ms in the browser on the same machine. On 518 validation clips, the browser and native Python chose the same label every time.

**How the test set was used.** All choices were made on the validation set. The code and model were frozen before this program was scored once on the test set. An earlier and much larger program from the same project had also been scored once (96.44%). Neither score was used to change this program.

**Against a neural network.** A small CNN with 187k parameters, trained by us on the same split, reached 95.79% on validation and 96.45% on test. This program is close to it but not better. Published neural networks do better still: BC-ResNet-8 reports 98.7% on this task.

**Limits.** The bonus in step 6 was chosen while looking at validation results, so the validation score is slightly optimistic. Each setting in [development.csv](results/development.csv) was fitted once, and differences under 0.3 points should not be trusted. The accuracy describes one-second clips. The microphone mode adds a simple loudness trigger that was only checked on simulated input. Short words such as "go", "down" and "on" are the hardest.

## Train it yourself

Download [Speech Commands v0.02](http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz) and its [test set](http://download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz), and extract each into its own folder.

```bash
python -m pip install torch
python train.py prepare --train speech_commands_v0.02 --test speech_commands_test_set_v0.02
python train.py fit
python benchmark.py data/dev.npz
```

`fit` overwrites `model.npz`. It took about four minutes on an A100 and is designed for a GPU with about 40 GB of free memory. PyTorch serves as a matrix library here, with autograd switched off. Training uses the 87,919 training clips plus four perturbed copies of each, 439,595 in total, generated once.

## Acknowledgments

This experiment was inspired by Jiayi Weng's [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/), and its form follows [OCR Without Neural Nets](https://github.com/YesianRohn/ocr-without-neural-nets).

The code is under the [MIT License](LICENSE). The clips in `samples/` come from [Speech Commands](https://arxiv.org/abs/1804.03209) by Google, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each is the first validation clip of its class, and the silence clip is cut from the dataset's background noise with its volume changed.
