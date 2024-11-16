# Machine learning from first principles

What does a classifier do between `fit` and `predict`? In [nearest neighbors](mla/knn.py), fitting stores the training data. The work happens when you ask for a prediction. In a [random forest](mla/ensemble/random_forest.py), fitting builds the trees first. You can follow both paths in Python, starting with the same two method calls.

[Set up](#set-up) · [Make a prediction](#make-a-prediction) · [Find an example](#find-an-example) · [Try PCA](#try-pca) · [Run tests](#run-tests) · [Troubleshooting](#troubleshooting)

## Set up

Open a terminal in the directory containing [requirements.txt](requirements.txt). The examples run directly from the checkout. Use a separate Python 3 environment so that the packages you install here stay local to this project.

**Linux or macOS**

```sh
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**On either platform**, install the dependencies and run the [nearest-neighbor example](demos/supervised/nearest_neighbors.py).

```sh
python -m pip install -r requirements.txt
python -m demos.supervised.nearest_neighbors
```

The script generates two datasets. It prints `regression mse` for the first and `classification accuracy` for the second. Lower mean squared error means smaller errors on average. Higher accuracy means more labels matched. The scores describe different tasks, so comparing their values directly tells you little.

For a shorter installation, the two Python snippets below need only NumPy and SciPy. Run `python -m pip install numpy scipy` if you want to try just those.

## Make a prediction

Start Python from the project directory and paste this example into the interpreter.

```python
from mla.knn import KNNClassifier

X = [[1.0], [2.0], [4.0], [8.0], [9.0]]
y = ["A", "A", "B", "B", "B"]

for k in (1, 3):
    model = KNNClassifier(k=k)
    model.fit(X, y)
    print(k, model.predict([[3.2]])[0])
```

Expected output

```text
1 B
3 A
```

The nearest training point to 3.2 is 4.0, labeled B. With three neighbors, 2.0 and 1.0 join the vote. Both are labeled A, so the prediction flips. The nested brackets in `[[3.2]]` represent one sample with one feature.

Follow the call through [BaseEstimator](mla/base/base.py), which stores the arrays, then [KNNBase._predict_x](mla/knn.py), which sorts the distances. The classifier counts labels. The regressor uses the same search and averages numeric targets instead. To see how this affects a larger dataset, change `k` in [the example](demos/supervised/nearest_neighbors.py) and rerun it with the same split.

## Find an example

The [demos](demos/) directory groups scripts by topic. For a path such as `demos/supervised/svm.py`, drop the extension and replace slashes with dots to run `python -m demos.supervised.svm`. The library imports still start with [`mla`](mla/). The [tests](tests/) directory groups checks by component.

### Supervised learning

| Question | Implementation | Example |
| --- | --- | --- |
| How do regression and classification share a training loop? | [Linear and logistic regression](mla/linear_models.py) | [Compare the two tasks](demos/supervised/linear_models.py) |
| How does the number of neighbors affect a prediction? | [KNN](mla/knn.py) | [Classification and regression](demos/supervised/nearest_neighbors.py) |
| How do class priors enter a prediction? | [Gaussian naive Bayes](mla/naive_bayes.py) | [Binary classification](demos/supervised/naive_bayes.py) |
| What changes when you swap a kernel? | [SVM](mla/svm/svm.py) and [kernels](mla/svm/kernerls.py) | [Linear and RBF kernels](demos/supervised/svm.py) |
| How do trees choose splits and combine predictions? | [Split search](mla/ensemble/tree.py) and [random forests](mla/ensemble/random_forest.py) | [Train a forest](demos/supervised/random_forest.py) |
| How does each tree build on earlier predictions? | [Gradient boosting](mla/ensemble/gbm.py) | [Boosted trees](demos/supervised/gbm.py) |

For pairwise feature interactions, read [the factorization machine implementation](mla/fm.py). It has no standalone example. When interpreting the [naive Bayes script](demos/supervised/naive_bayes.py), check the scoring call. The printed label says accuracy, but the value is ROC AUC calculated from the second probability column.

### Unsupervised learning

| Implementation | What to look for in the example |
| --- | --- |
| [K-means](mla/kmeans.py) | [Plot clusters and centroids](demos/unsupervised/kmeans.py) and compare random initialization with K-means++. |
| [Gaussian mixtures](mla/gaussian_mixture.py) | [Compare the two cluster models](demos/unsupervised/gaussian_mixture.py) on stretched groups of points. |
| [Principal component analysis](mla/pca.py) | [Fit on the training split](demos/unsupervised/pca.py) and reuse that projection on the test split. |
| [t-SNE](mla/tsne.py) | [Project ten features onto a plane](demos/unsupervised/tsne.py) and color the result by class. |
| [Restricted Boltzmann machines](mla/rbm.py) | [Plot a moving average](demos/unsupervised/rbm.py) of the training errors. |

### Neural networks and reinforcement learning

Start with the [multilayer perceptron](demos/neural_networks/mlp.py). Follow a batch through [the training loop](mla/neuralnet/nnet.py), [layers](mla/neuralnet/layers/basic.py), [loss functions](mla/neuralnet/loss.py) and [optimizer updates](mla/neuralnet/optimizers.py).

- [Handwritten digits](demos/neural_networks/convnet_mnist.py) uses [convolutions and pooling](mla/neuralnet/layers/convnet.py). The [loader](mla/datasets/base.py) reads the [bundled MNIST files](mla/datasets/data/mnist/) and returns images with one channel and 28 × 28 pixels.
- [Binary addition](demos/neural_networks/binary_add.py) feeds bits to an [LSTM](mla/neuralnet/layers/recurrent/lstm.py) starting with the least significant bit. [Text generation](demos/neural_networks/text_generation.py) instead predicts the next character from a 40-character window.
- [CartPole](demos/reinforcement/cartpole.py) connects a dense network to the [deep Q-learning agent](mla/rl/dqn.py). Trace how the agent stores transitions and samples them for the next update. See [compatibility notes](#troubleshooting) before running it.

## Try PCA

Fit a single axis to points along a diagonal. The held-out point at the training mean should project to zero.

```python
import numpy as np
from mla.pca import PCA

train = np.array([[0., 0.], [1., 1.], [2., 2.]])
test = np.array([[1., 1.], [3., 3.]])
pca = PCA(n_components=1, solver="svd")
pca.fit(train)
projected = pca.transform(test)
print(projected.shape)
print(np.round(np.abs(projected[:, 0]), 3).tolist())
```

The shape is `(2, 1)`, one coordinate per test point. The distances from the center are `[0.0, 2.828]`. Taking absolute values accounts for either orientation of the fitted axis. In the [larger example](demos/unsupervised/pca.py), notice that the same fitted object transforms both splits. Fitting again on the test data would give the classifier coordinates in a different basis.

## Run tests

The [development requirements](requirements-dev.txt) include the runtime packages and pytest. Run a small group first, then the full suite.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q tests/metrics
python -m pytest -q tests
```

The [metric tests](tests/metrics/test_metrics.py) check individual calculations. The [estimator tests](tests/estimators/) train models and check their scores. The [neural network tests](tests/neural_networks/) cover activations and optimizers. The [PCA accuracy test](tests/estimators/test_reduction.py) is marked as skipped.

## Run with Docker

The [Dockerfile](Dockerfile) installs the runtime requirements and copies the examples and library. The default command runs nearest neighbors. Pass another module after the image name to choose a different example.

```sh
docker build -t mla-examples .
docker run --rm mla-examples
docker run --rm mla-examples python -m demos.supervised.linear_models
```

## Troubleshooting

- **Python cannot find `mla` or `demos`.** Run commands from the folder containing both directories. The earlier flat layout used `demos.linear_models`. Run `python -m demos.supervised.linear_models` in this layout.
- **A plot never appears.** Some examples call `plt.show()`. On a machine without a display, save the figure with `plt.savefig("plot.png")` before that call.
- **A recurrent example fails at startup.** The [text loader](mla/datasets/base.py) calls `.decode()` on text already read as a string in Python 3. It also uses `np.bool`, and the binary addition example uses `np.int`. These legacy aliases are unavailable in some NumPy versions. Use a UTF-8 text reader and the built-in `bool` and `int` types when adapting these examples.
- **CartPole cannot import Gym or unpack a step.** Gym is optional and absent from the default requirements. The [agent](mla/rl/dqn.py) expects `reset()` to return an observation and `step()` to return four values. Check those signatures before choosing a Gym environment.

## Credits

The implementations come from [MLAlgorithms by Artem Golubin and contributors](https://github.com/rushter/MLAlgorithms/tree/4558cd390b57c7bd32824aa49dd073a2a45cc259). See the original [author list](https://github.com/rushter/MLAlgorithms/blob/4558cd390b57c7bd32824aa49dd073a2a45cc259/AUTHORS) and [MIT license](https://github.com/rushter/MLAlgorithms/blob/4558cd390b57c7bd32824aa49dd073a2a45cc259/LICENSE).
