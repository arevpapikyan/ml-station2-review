
**Bug**

* `input_shape=(224, 224, 3)` in `Conv2D` is deprecated. The notebook's own output shows the Keras warning. Use `keras.Input(shape=(224,224,3))` as the first layer.

**Unused code**

* `pandas`, `numpy`, `matplotlib.pyplot`, and `datasets` are imported but never used.

**Reproducibility & structure**

* Only the dataset shuffle has a fixed seed. No `tf.random.set_seed(...)` for weights or training, so results vary run to run.
* The split logic (`int(len(data)*0.7)`, `int(len(data)*0.3)+1`) is unclear. A comment or `tf.keras.utils.split_dataset` would help.

**Suspicious result, worth double checking**

* Test accuracy hits 99.18% after just 5 epochs on ~8,100 images across 27 classes. This can signal data leakage, especially if images come from video frames where near-duplicate frames land in both train and test. Worth checking the source data for this.

**Output & evaluation gaps**

* No validation set, so overfitting can't be tracked mid-training.
* No visualizations: no sample images, no accuracy/loss curves, no confusion matrix.
* No per-class breakdown despite 27 classes, where some signs likely get confused with each other.

**Minor**

* `epochs=5` and `batch_size=32` are hardcoded with no explanation.
