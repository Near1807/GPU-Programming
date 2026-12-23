import numpy as np


def point_index(row: int, col: int, cols: int) -> int:
    """Return the position of a grid point in the flat list of points.

    Args:
        row: Row of the point, starting at 0.
        col: Column of the point, starting at 0.
        cols: Number of points in one row.

    Returns:
        Index of the point in the list, starting at 0.
    """
    return cols * row + col

def axis_coordinate(i: int, count: int, spacing: float) -> float:
    """Return the coordinate of a point on one axis, with the row centered on 0.

    Args:
        i: Number of the point in the row, starting at 0.
        count: Number of points in the row.
        spacing: Distance between two neighbouring points.

    Returns:
        Coordinate of the point on the axis.
    """
    return (i * spacing) - ((count - 1) * spacing / 2)

def point_position(row: int, col: int, rows: int, cols: int,
                   spacing: float, height: float) -> tuple[float, float, float]:
    """Return the starting position of one point of the flat cloth.

    Args:
        row: Row of the point, starting at 0.
        col: Column of the point, starting at 0.
        rows: Number of rows of the cloth.
        cols: Number of points in one row.
        spacing: Distance between two neighbouring points.
        height: Height of the cloth on the y axis.

    Returns:
        The (x, y, z) position of the point.
    """
    x = axis_coordinate(col, cols, spacing)
    y = height
    z = axis_coordinate(row, rows, spacing)
    return (x, y, z)


def create_positions(rows: int, cols: int, spacing: float, height: float) -> np.ndarray:
    """Create the starting positions of all the points of the cloth.

    Args:
        rows: Number of rows of the cloth.
        cols: Number of points in one row.
        spacing: Distance between two neighbouring points.
        height: Height of the cloth on the y axis.

    Returns:
        Array of shape (rows * cols, 4) in float32, one point per line: x, y, z, 0.
    """
    positions = np.zeros((rows * cols, 4), dtype=np.float32)
    for elem in range(positions.shape[0]):
        row = elem //cols
        col = elem % cols
        positions[elem, :3] = point_position(row, col, rows, cols, spacing, height)
        positions[elem, 3] = 0.0
    return positions


def print_grid(rows: int, cols: int) -> None:
    """Print the point indices laid out as the cloth grid.

    Args:
        rows: Number of rows of the cloth.
        cols: Number of points in one row.

    Returns:
        None. The grid is printed in the terminal.
    """
    for row in range(rows):
        print([point_index(row, col, cols) for col in range(cols)])


def print_positions(positions: np.ndarray) -> None:
    """Print the point indices as a grid, using only the positions of a flat cloth.

    Args:
        positions: Array of points, one per line: x, y, z, 0.

    Returns:
        None. The grid is printed in the terminal.
    """
    x_values, cols_of_points = np.unique(positions[:, 0], return_inverse=True)
    z_values, rows_of_points = np.unique(positions[:, 2], return_inverse=True)

    grid = np.zeros((len(z_values), len(x_values)), dtype=int)
    for index in range(len(positions)):
        grid[rows_of_points[index], cols_of_points[index]] = index
    print(grid)


def square_triangles(row: int, col: int, cols: int) -> list[int]:
    """Return the two triangles of one square of the grid.

    Args:
        row: Row of the top left point of the square.
        col: Column of the top left point of the square.
        cols: Number of points in one row of the cloth.

    Returns:
        Six point indices: two triangles, counter-clockwise seen from above.
    """
    a = point_index(row, col, cols)
    b = point_index(row, col + 1, cols)
    c = point_index(row + 1, col, cols)
    d = point_index(row + 1, col + 1, cols)
    return [a, c, d, a, d, b]

def create_triangles(rows: int, cols: int) -> np.ndarray:
    """Create the triangle indices of the whole cloth.

    Args:
        rows: Number of rows of the cloth.
        cols: Number of points in one row.

    Returns:
        Flat array of point indices in uint32, three per triangle.
    """
    indices = []
    for row in range(rows - 1):
        for col in range(cols - 1):
            indices.extend(square_triangles(row, col, cols))
    return np.array(indices, dtype=np.uint32)



def neighbour_index(row: int, col: int, d_row: int, d_col: int,
                    rows: int, cols: int) -> int:
    """Return the index of a neighbouring point, or -1 if it is outside the cloth.

    Args:
        row: Row of the point.
        col: Column of the point.
        d_row: Row offset towards the neighbour.
        d_col: Column offset towards the neighbour.
        rows: Number of rows of the cloth.
        cols: Number of points in one row.

    Returns:
        Index of the neighbour, or -1.
    """
    r = row + d_row
    c = col + d_col
    if r < 0 or r >= rows or c < 0 or c >= cols:
        return -1
    return point_index(r, c, cols)



SPRING_OFFSETS = [
    (-1, 0), (1, 0), (0, -1), (0, 1),      # structural
    (-1, -1), (-1, 1), (1, -1), (1, 1),    # shear
    (-2, 0), (2, 0), (0, -2), (0, 2),      # bend
]


def point_neighbours(row: int, col: int, rows: int, cols: int) -> list[int]:
    """Return the twelve spring neighbours of one point.

    Args:
        row: Row of the point.
        col: Column of the point.
        rows: Number of rows of the cloth.
        cols: Number of points in one row.

    Returns:
        Twelve indices: 4 structural, 4 shear, 4 bend. -1 means no neighbour.
    """
    return [neighbour_index(row, col, d_row, d_col, rows, cols)
            for d_row, d_col in SPRING_OFFSETS]


def create_springs(rows: int, cols: int) -> np.ndarray:
    """Create the spring connectivity of the whole cloth.

    Args:
        rows: Number of rows of the cloth.
        cols: Number of points in one row.

    Returns:
        Flat array in int32, twelve neighbour indices per point.
    """
    springs = []
    for row in range(rows):
        for col in range(cols):
            springs.extend(point_neighbours(row, col, rows, cols))
    return np.array(springs, dtype=np.int32)


def create_sphere_positions(center: tuple, radius: float,
                            rows: int, cols: int) -> np.ndarray:
    """Create the points of a sphere, organised as a grid.

    Args:
        center: Centre of the sphere (x, y, z).
        radius: Radius of the sphere.
        rows: Number of parallels, from the top pole to the bottom pole.
        cols: Number of meridians; the last one closes the sphere on the first.

    Returns:
        Array of shape (rows * cols, 4) in float32: x, y, z, 0.
    """
    positions = np.zeros((rows * cols, 4), dtype=np.float32)
    for row in range(rows):
        theta = np.pi * row / (rows - 1)          # 0 = top, pi = bottom
        for col in range(cols):
            phi = 2 * np.pi * col / (cols - 1)    # full turn
            direction = (np.sin(theta) * np.cos(phi),
                         np.cos(theta),
                         np.sin(theta) * np.sin(phi))
            positions[point_index(row, col, cols), :3] = center + radius * np.array(direction)
    return positions


def grid_size(width: float, length: float, density: float) -> tuple:
    """Compute the grid needed for a cloth of a given size and point density.

    Args:
        width: Size of the cloth along x, in metres.
        length: Size of the cloth along z, in metres.
        density: Number of points per metre.

    Returns:
        (rows, cols, spacing), where spacing is the distance between two neighbours.
    """
    spacing = 1.0 / density
    cols = round(width * density) + 1
    rows = round(length * density) + 1
    return rows, cols, spacing
