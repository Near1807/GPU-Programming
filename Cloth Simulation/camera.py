import numpy as np



class Camera:
    """Camera orbiting around a target point."""

    def __init__(self, radius: float = 3.0, longitude: float = 0.0, latitude: float = np.pi / 6, target: tuple = (0.0, 0.0, 0.0), fovy: float = 45.0, aspect: float = 640/480, near: float = 0.1, far: float = 100.0):
        """Store the settings of the camera.

        Args:
            target: Point the camera looks at.
            fovy: Vertical angle of view, in degrees.
            aspect: Width of the window divided by its height.
            near: Closest visible distance.
            far: Farthest visible distance.
        """
        self.radius = radius
        self.longitude = longitude
        self.latitude = latitude
        self.target = np.array(target)
        self.up = np.array((0.0, 1.0, 0.0))
        self.fovy = fovy
        self.aspect = aspect
        self.near = near
        self.far = far
        self.pointer_down = False
        self.last_x = 0.0
        self.last_y = 0.0



    def position(self) -> np.ndarray:
        """Return the current position of the camera.

        Returns:
            Array (x, y, z) of the camera position.
        """
        x = np.cos(self.latitude) * np.cos(self.longitude)
        y = np.sin(self.latitude)
        z = np.cos(self.latitude) * np.sin(self.longitude)
        return self.target + self.radius * np.array([x, y, z])

    def axes(self) -> tuple:
        """Return the three directions of the camera.

        Returns:
            Three arrays of length 1: forward (f), right (r) and up (u).
        """
        f = (self.target - self.position())/np.linalg.norm(self.target - self.position())
        r = np.cross(f, self.up)/np.linalg.norm(np.cross(f, self.up))
        u = np.cross(r, f)/np.linalg.norm(np.cross(r, f))
        return f, r, u


    def view_matrix(self) -> np.ndarray:
        """Return the matrix converting world coordinates to camera coordinates.

        Returns:
            4x4 array in float32.
        """
        eye = self.position()
        f, r, u = self.axes()
        return np.array([
            [r[0], r[1], r[2], -np.dot(eye, r)],
            [u[0], u[1], u[2], -np.dot(eye, u)],
            [-f[0], -f[1], -f[2], -np.dot(eye, -f)],
            [0, 0, 0, 1]],
        dtype=np.float32)

    def projection_matrix(self) -> np.ndarray:
        """Return the matrix converting camera coordinates to clip coordinates.

        Returns:
            4x4 array in float32.
        """
        angle = self.fovy * np.pi / 180
        yspan = self.near * np.tan(angle)
        xspan = yspan * self.aspect

        x_scale = 2 * self.near / xspan
        y_scale = 2 * self.near / yspan
        z_scale = -(self.far + self.near) / (self.far - self.near) / 2 - 0.5
        z_shift = -self.far * self.near / (self.far - self.near)

        return np.array([
            [x_scale, 0, 0, 0],
            [0, y_scale, 0, 0],
            [0, 0, z_scale, z_shift],
            [0, 0, -1, 0],
        ], dtype=np.float32)


    def orbit(self, dx: float, dy: float) -> None:
        """Rotate the camera around its target.

        Args:
            dx: Horizontal mouse movement, in pixels.
            dy: Vertical mouse movement, in pixels.

        Returns:
            None. longitude and latitude are updated.
        """
        self.longitude = (self.longitude + dx * 0.01)
        self.latitude = np.clip((self.latitude + dy * 0.01),-1.5,1.5)

    def process_event(self, event: dict) -> None:
        """Move the camera according to a mouse event.

        Args:
            event: Event sent by the window.

        Returns:
            None. The camera settings are updated.
        """
        if event["event_type"] == "pointer_down":
            self.pointer_down = True
        elif event["event_type"] == "pointer_up":
            self.pointer_down = False
        elif event["event_type"] == "pointer_move":
            if self.pointer_down:
                self.orbit(event["x"] - self.last_x, event["y"] - self.last_y)
            self.last_x = event["x"]
            self.last_y = event["y"]
        elif event["event_type"] == "wheel":
            self.radius = max(0.5, self.radius + event["dy"] * 0.01)