# 不用神经网络的关键词识别

**427 行 Python 能在 Speech Commands 上做到多少？**

[在浏览器里试用](https://swagshaw.github.io/kws-without-neural-nets/) · [测试集结果](results/test.json) · [English](README.md)

这个程序识别十个英文单词（yes、no、up、down、left、right、on、off、stop、go），并把它们和静音、其他单词分开。它只用手写特征和两步闭式求解，训练和推理都不用神经网络、梯度下降或预训练特征。

在 Speech Commands v2 官方 12 类测试集上，类别均衡准确率为 **95.96%**。模型 6.4 MB，推理只需要 NumPy。

[![浏览器演示：识别出的单词、12 类得分和中间图像](docs/preview.jpg)](https://swagshaw.github.io/kws-without-neural-nets/)

## 快速开始

```bash
git clone https://github.com/swagshaw/kws-without-neural-nets.git
cd kws-without-neural-nets
python -m pip install -r requirements.txt
python kws.py samples/stop.wav
```

输入为 16 kHz 单声道 16 位音频。不足一秒会补齐，超过一秒取最响的一秒。得分是回归输出，不是概率。

## 原理

1. **把声音画成图。** 40 个频带、101 帧的 log-mel 图，用这一条自己的均值和离散程度归一化。
2. **把单词对齐。** 一条规则把能量重心移到中间，并把时长向标准长度拉近一半。开发过程中，对齐带来的提升最大。
3. **量边缘。** 和经典计算机视觉一样，统计八个方向的梯度，在两种网格上汇总。图上的斜边就是移动的共振峰。
4. **量先后关系。** 对六个方向，统计在时间、频率或两者上相隔三格时，哪个方向后面跟着哪个方向。
5. **打分。** 8,036 个数投影到 340 个，再用二次多项式给出 12 个得分。投影来自特征分解，多项式权重来自一次 Cholesky 求解。
6. **检查是不是背景。** 说话声有起伏。如果一条录音的响度一直很平，就给静音加 0.3 分。

[kws.py](kws.py) 包含第 1 到第 6 步，[train.py](train.py) 准备数据并求解模型，[benchmark.py](benchmark.py) 负责评测。三个文件共 **427 行**，含注释和空行；网页和 Web Worker 另有 271 行。网页通过 [Pyodide](https://pyodide.org) 运行同一份 `kws.py`，录音不会离开你的设备。

## 结果

| 数据 | 条数 | 均衡准确率 | 95% 区间 | 普通准确率 |
| :--- | ---: | ---: | ---: | ---: |
| 验证集 | 10,351 | 95.69 | 95.14 至 96.21 | 93.58 |
| 官方测试集 | 4,890 | **95.96** | 95.39 至 96.49 | 95.97 |

测试集各类召回率（%）：

| yes | no | up | down | left | right | on | off | stop | go | silence | unknown |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 98.3 | 96.3 | 96.2 | 93.1 | 97.3 | 96.7 | 94.4 | 96.5 | 98.5 | 92.5 | 99.8 | 91.7 |

在 Apple 芯片的 Mac 上，单核每条约 3.8 毫秒，同一台机器的浏览器里约 8 毫秒。在 518 条验证集录音上，浏览器和本地 Python 给出的标签完全相同。

**测试集的使用。** 所有选择都在验证集上做出。代码和模型冻结之后，这个程序在测试集上只评了一次。同一项目里更早、也大得多的一个程序也评过一次（96.44%）。两个分数都没有用来修改这个程序。

**和神经网络比。** 我们在同样的划分上训练的小 CNN（18.7 万参数）验证集 95.79%，测试集 96.45%。这个程序与它接近，但没有超过它。已发表的神经网络更高，BC-ResNet-8 在这个任务上报告 98.7%。

**局限。** 第 6 步的加分是看着验证集结果定的，所以验证集分数略偏乐观。[development.csv](results/development.csv) 里每个设置只拟合了一次，0.3 个点以内的差别不可信。准确率针对的是一秒录音；麦克风模式另加了一个简单的响度触发，只在模拟输入上检查过。最难的是 go、down、on 这类短词。

## 自己训练

下载 [Speech Commands v0.02](http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz) 和它的[测试集](http://download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz)，分别解压到单独的文件夹。

```bash
python -m pip install torch
python train.py prepare --train speech_commands_v0.02 --test speech_commands_test_set_v0.02
python train.py fit
python benchmark.py data/dev.npz
```

`fit` 会覆盖 `model.npz`。它在 A100 上约需四分钟，建议使用有约 40 GB 空闲显存的显卡。PyTorch 在这里只当矩阵库用，自动求导是关闭的。训练数据是 87,919 条训练录音，加上每条四份一次性生成的扰动副本，共 439,595 条。

## 致谢

本实验受 Jiayi Weng 的 [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/) 启发，形式参考了 [OCR Without Neural Nets](https://github.com/YesianRohn/ocr-without-neural-nets)。

代码采用 [MIT 许可证](LICENSE)。`samples/` 里的录音来自 Google 的 [Speech Commands](https://arxiv.org/abs/1804.03209)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可：每类取验证集里的第一条，静音那条截自数据集的背景噪声并调整了音量。
