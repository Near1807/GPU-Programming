import wgpu
from imgui_bundle import imgui
from wgpu.utils.imgui import ImguiRenderer
from rendercanvas.auto import RenderCanvas, loop

from camera import Camera
from cloth import Cloth
from renderer import Renderer
from simulation import Simulation
from fabric import fabric_parameters, stable_substeps
from points_management import grid_size

GRAVITY = (0.0, -9.81, 0.0)
SPHERE_RADIUS = 0.5
SPHERE_CENTER = (0.0, 0.0, 0.0)
CLOTH_SIZE = 2.0
DENSITY = 50
FABRIC = 0 # 0 = thin, 1 = thick

class App:
    """Connects the window, the cloth, the camera and the renderer."""

    def __init__(self):
        """Open the window and create all the parts of the program."""
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        device = adapter.request_device_sync()

        self.canvas = RenderCanvas(size=(900, 600), title="Cloth Simulation",
                                   update_mode="continuous", max_fps=60)
        self.context = self.canvas.get_wgpu_context()
        texture_format = self.context.get_preferred_format(adapter)
        self.context.configure(device=device, format=texture_format)

        self.camera = Camera(aspect=900 / 600)

        self.canvas.add_event_handler(
            self.on_pointer,
            "pointer_down", "pointer_up", "pointer_move", "wheel",
        )

        self.device = device
        self.texture_format = texture_format
        self.fabric = FABRIC
        self.gravity = -GRAVITY[1]   # positive strength, pointing down
        self.size = CLOTH_SIZE
        self.sphere_radius = SPHERE_RADIUS
        self.density = DENSITY
        self.build_scene()
        self.imgui_renderer = ImguiRenderer(device, self.canvas)

    def build_scene(self):
        """Create (or recreate) the cloth, its renderer and its simulation."""
        rows, cols, spacing = grid_size(self.size, self.size, self.density)
        self.cloth = Cloth(rows, cols, spacing, self.sphere_radius + 0.3)
        self.renderer = Renderer(self.device, self.texture_format, self.cloth,
                                 SPHERE_CENTER, self.sphere_radius)
        parameters = fabric_parameters(self.fabric, rows * cols, spacing)
        self.substeps = stable_substeps(parameters)
        dt = 1 / 60 / self.substeps
        self.simulation = Simulation(self.device, self.cloth, (0.0, -self.gravity, 0.0),
                                     parameters["mass"], dt,
                                     parameters["stiffness"], parameters["damping"],
                                     parameters["collision_stiffness"],
                                     self.sphere_radius, SPHERE_CENTER,
                                     parameters["friction"],
                                     parameters["contact_damping"],
                                     parameters["air_drag"])

    def slider(self, label: str, value: float, low: float, high: float) -> tuple:
        """Draw one slider of the control window.

        Args:
            label: Text shown next to the slider.
            value: Current value.
            low: Smallest value.
            high: Largest value.

        Returns:
            (value, released), where released is True when the user lets go.
        """
        _, value = imgui.slider_float(label, value, low, high)
        return value, imgui.is_item_deactivated_after_edit()

    def update_gui(self):
        """Draw the control window and rebuild the scene when needed."""
        imgui.set_next_window_size(imgui.ImVec2(380, 230), imgui.Cond_.once)
        imgui.begin("Controls", None)
        restart = imgui.button("Restart")
        self.fabric, fabric_done = self.slider("Fabric", self.fabric, 0.0, 1.0)
        self.gravity, gravity_done = self.slider("Gravity", self.gravity, 0.0, 50)
        self.size, size_done = self.slider("Size", self.size, 0.5, 5)
        self.sphere_radius, radius_done = self.slider("Radius", self.sphere_radius, 0.2, 1)
        self.density, density_done = self.slider("Density", self.density, 5.0, 100.0)
        imgui.end()
        if restart or fabric_done or gravity_done or size_done or radius_done or density_done:
            self.build_scene()

    def on_pointer(self, event):
        """Send a mouse event to the camera, unless the GUI is using the mouse.

        Args:
            event: Event dictionary given by the canvas.
        """
        if event["event_type"] != "pointer_up" and imgui.get_io().want_capture_mouse:
            return
        self.camera.process_event(event)

    def draw_frame(self):
        """Run one simulation step, then draw the cloth.

        Returns:
            None.
        """
        for _ in range(self.substeps):
            self.simulation.step()
        self.renderer.draw(
            self.context.get_current_texture(),
            self.camera,
            self.simulation.positions[self.simulation.current],
        )
        self.imgui_renderer.render()

    def run(self):
        """Start the display loop until the window is closed.

        Returns:
            None.
        """
        self.canvas.request_draw(self.draw_frame)
        self.imgui_renderer.set_gui(self.update_gui)
        loop.run()


if __name__ == "__main__":
    App().run()
