import numpy as np
from points_management import *

class Cloth:
    """Settings and data of one rectangular cloth."""

    def __init__(self, rows: int, cols: int, spacing: float, height: float):
        """Store the settings and create the starting positions.

        Args:
            rows: Number of rows of the cloth.
            cols: Number of points in one row.
            spacing: Distance between two neighbouring points.
            height: Height of the cloth on the y axis.
        """
        self.rows = rows
        self.cols = cols
        self.spacing = spacing
        self.height = height
        self.positions = create_positions(rows, cols, spacing, height)
        self.triangles = create_triangles(rows,cols)
        self.velocities = np.zeros_like(self.positions)
        self.springs = create_springs(rows, cols)
        


