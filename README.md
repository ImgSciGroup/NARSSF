# NARSSF

遥感影像分类实验代码，结合区域生长、空谱特征和支持向量机（SVM）。`Shape_feature/` 包含形状特征实验，`MRF/` 包含 MRF 和 CRF 后处理脚本。

## 运行主实验

```bash
python -m pip install numpy opencv-python matplotlib scikit-learn
```

`main.py` 默认使用 Scale32。请准备输入影像、三张与影像对齐的平滑特征图和训练样本文本。样本每行格式为 `类别,行坐标,列坐标`，默认使用 1 至 6 类。调整脚本中的输入和输出路径后，在仓库根目录运行 `python main.py`。数据需另行准备。

主脚本使用 `np.float`，该别名在 [NumPy 1.24](https://numpy.org/doc/1.24/release/1.24.0-notes.html#expired-deprecations) 起不可用。可使用兼容的旧版 NumPy 环境，或在本地将其替换为 `float`。

`Shape_feature/SCI(Shape-Compactness-Index).py` 中的 `Claffifier()` 尚未实现，单独运行该脚本会报语法错误。主脚本不引用该文件。
