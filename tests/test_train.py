from sklearn.datasets import load_breast_cancer
def test_dataset_shape():
    d = load_breast_cancer()
  assert d.data.shape == (569, 30)
assert set(d.target) == {0, 1}
