"""Read immutable page teachers; retain coordinate transforms and ignore regions."""

import numpy as np

def normalize(image, rgb=True):
    image = (image[:, :, ::-1] if rgb else image).astype(np.float32) / 255
    image = (image - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    return image.transpose(2, 0, 1).copy()

def map_quad(points, matrix):
    return np.c_[points, np.ones(len(points))].dot(matrix.T)[:, :2].astype(np.float32)
