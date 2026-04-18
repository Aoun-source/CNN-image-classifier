"""
Unit Tests - CNN Image Classifier
Author: Syed Aoun Haider
Run: pytest tests/test_model.py -v
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from model import build_cnn_model, compile_model


class TestCNNModel:

    def test_model_output_shape(self):
        """Model output shape should match (batch, num_classes)."""
        model = build_cnn_model(input_shape=(32, 32, 3), num_classes=10)
        dummy = np.random.rand(4, 32, 32, 3).astype('float32')
        output = model.predict(dummy, verbose=0)
        assert output.shape == (4, 10), f"Expected (4,10), got {output.shape}"

    def test_output_probabilities_sum_to_one(self):
        """Softmax outputs should sum to 1 per sample."""
        model = build_cnn_model()
        dummy = np.random.rand(8, 32, 32, 3).astype('float32')
        output = model.predict(dummy, verbose=0)
        np.testing.assert_allclose(output.sum(axis=1), np.ones(8), atol=1e-5)

    def test_model_compiles_without_error(self):
        """Model compilation should not raise any exceptions."""
        model = build_cnn_model()
        compiled = compile_model(model, learning_rate=1e-3)
        assert compiled.optimizer is not None

    def test_custom_num_classes(self):
        """Model should support custom number of classes."""
        model = build_cnn_model(num_classes=5)
        dummy = np.random.rand(2, 32, 32, 3).astype('float32')
        output = model.predict(dummy, verbose=0)
        assert output.shape[-1] == 5

    def test_model_trainable_params_positive(self):
        """Model must have trainable parameters."""
        model = build_cnn_model()
        assert model.count_params() > 0

    def test_model_has_correct_layers(self):
        """Model should contain BatchNormalization and Dropout layers."""
        model = build_cnn_model()
        layer_types = [type(l).__name__ for l in model.layers]
        assert 'BatchNormalization' in layer_types
        assert 'Dropout' in layer_types

    def test_no_nan_in_output(self):
        """Model output must not contain NaN values."""
        model = build_cnn_model()
        dummy = np.random.rand(4, 32, 32, 3).astype('float32')
        output = model.predict(dummy, verbose=0)
        assert not np.isnan(output).any(), "Model output contains NaN"
