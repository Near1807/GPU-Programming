import numpy as np
import wgpu
from renderer import load_shader_module

def create_buffer_pair(device: wgpu.GPUDevice, data: np.ndarray, usage: int) -> list:
    """Create two GPU buffers of the same size, both filled with the same data.

    Args:
        device: Connection to the GPU.
        data: Initial content of the buffers.
        usage: Allowed uses of the buffers.

    Returns:
        List of two buffers: A and B.
    """
    return [device.create_buffer_with_data(data=data, usage=usage) for _ in range(2)]


def create_params_buffer(device: wgpu.GPUDevice, gravity: tuple, mass: float, dt: float,
                         spacing: float, stiffness: tuple, damping: float,
                         collision_stiffness: float, sphere_radius: float,
                         sphere_center: tuple, friction: float,
                         contact_damping: float, air_drag: float) -> wgpu.GPUBuffer:
    """Create the uniform buffer holding the simulation settings.

    Args:
        device: Connection to the GPU.
        gravity: Acceleration of gravity (x, y, z).
        mass: Mass of one point.
        dt: Duration of one time step, in seconds.
        spacing: Rest distance between two neighbouring points.
        stiffness: Spring stiffness (structural, shear, bend).
        damping: Damping coefficient of the springs.
        collision_stiffness: Stiffness of the sphere contact.
        sphere_radius: Radius of the sphere.
        sphere_center: Centre of the sphere (x, y, z).
        friction: Friction coefficient on the sphere.
        contact_damping: Damping of the normal velocity in contact with the sphere.
        air_drag: Air resistance on one point.

    Returns:
        Uniform buffer laid out like the WGSL struct Params.
    """
    data = np.array([*gravity, mass, dt, spacing, *stiffness, damping,
                     collision_stiffness, sphere_radius, *sphere_center, friction,
                     contact_damping, air_drag, 0.0, 0.0],
                    dtype=np.float32)
    return device.create_buffer_with_data(data=data, usage=wgpu.BufferUsage.UNIFORM)


def create_simulation_layout(device: wgpu.GPUDevice) -> wgpu.GPUBindGroupLayout:
    """Describe the data received by the simulation shader.

    Args:
        device: Connection to the GPU.

    Returns:
        Bind group layout: params, two inputs, two outputs.
    """
    types = [
        wgpu.BufferBindingType.uniform,
        wgpu.BufferBindingType.read_only_storage,
        wgpu.BufferBindingType.read_only_storage,
        wgpu.BufferBindingType.storage,
        wgpu.BufferBindingType.storage,
        wgpu.BufferBindingType.read_only_storage,   # springs
    ]
    return device.create_bind_group_layout(
        entries=[
            {
                "binding": binding,
                "visibility": wgpu.ShaderStage.COMPUTE,
                "buffer": {"type": buffer_type},
            }
            for binding, buffer_type in enumerate(types)
        ]
    )


def create_simulation_pipeline(device: wgpu.GPUDevice,
                               layout: wgpu.GPUBindGroupLayout) -> wgpu.GPUComputePipeline:
    """Create the compute pipeline of the cloth simulation.

    Args:
        device: Connection to the GPU.
        layout: Bind group layout of the simulation data.

    Returns:
        The compute pipeline.
    """
    shader_module = load_shader_module(device, "simulation.wgsl")
    return device.create_compute_pipeline(
        layout=device.create_pipeline_layout(bind_group_layouts=[layout]),
        compute={"module": shader_module, "entry_point": "main"},
    )


def create_simulation_bind_groups(device: wgpu.GPUDevice, layout: wgpu.GPUBindGroupLayout,
                                  params: wgpu.GPUBuffer, positions: list,
                                  velocities: list, springs: wgpu.GPUBuffer) -> list:
    """Create the two bind groups that swap inputs and outputs.

    Args:
        device: Connection to the GPU.
        layout: Bind group layout of the simulation data.
        params: Uniform buffer of the settings.
        positions: Pair of position buffers, A and B.
        velocities: Pair of velocity buffers, A and B.
        springs: Buffer of the neighbour indices.

    Returns:
        List of two bind groups: A to B, then B to A.
    """
    bind_groups = []
    for source, target in ((0, 1), (1, 0)):
        buffers = [params, positions[source], velocities[source],
                   positions[target], velocities[target], springs]
        bind_groups.append(device.create_bind_group(
            layout=layout,
            entries=[{"binding": binding, "resource": {"buffer": buffer}}
                     for binding, buffer in enumerate(buffers)],
        ))
    return bind_groups



class Simulation:
    """Cloth simulation running on the GPU."""

    def __init__(self, device: wgpu.GPUDevice, cloth, gravity: tuple,
                 mass: float, dt: float, stiffness: tuple, damping: float,
                 collision_stiffness: float, sphere_radius: float,
                 sphere_center: tuple, friction: float, contact_damping: float,
                 air_drag: float):
        """Create once all the GPU objects used by the simulation.

        Args:
            device: Connection to the GPU.
            cloth: Cloth that provides starting positions and velocities.
            gravity: Acceleration of gravity (x, y, z).
            mass: Mass of one point.
            dt: Duration of one time step, in seconds.
            stiffness: Spring stiffness (structural, shear, bend).
            damping: Damping coefficient of the springs.
            collision_stiffness: Stiffness of the sphere contact.
            sphere_radius: Radius of the sphere.
            sphere_center: Centre of the sphere (x, y, z).
            friction: Friction coefficient on the sphere.
            contact_damping: Damping of the normal velocity in contact with the sphere.
            air_drag: Air resistance on one point.
        """
        self.device = device
        self.point_count = len(cloth.positions)
        self.current = 0  # which buffer of each pair holds the latest state

        usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
        self.positions = create_buffer_pair(device, cloth.positions,
                                            usage | wgpu.BufferUsage.VERTEX)
        self.velocities = create_buffer_pair(device, cloth.velocities, usage)

        springs = device.create_buffer_with_data(
            data=cloth.springs, usage=wgpu.BufferUsage.STORAGE
        )
        params = create_params_buffer(device, gravity, mass, dt, cloth.spacing,
                                      stiffness, damping, collision_stiffness,
                                      sphere_radius, sphere_center, friction,
                                      contact_damping, air_drag)
        layout = create_simulation_layout(device)
        self.pipeline = create_simulation_pipeline(device, layout)
        self.bind_groups = create_simulation_bind_groups(
            device, layout, params, self.positions, self.velocities, springs
        )

    def step(self) -> None:
        """Move the cloth forward by one time step.

        Returns:
            None. self.current now points to the new state.
        """
        command_encoder = self.device.create_command_encoder()
        compute_pass = command_encoder.begin_compute_pass()
        compute_pass.set_pipeline(self.pipeline)
        compute_pass.set_bind_group(0, self.bind_groups[self.current])
        compute_pass.dispatch_workgroups((self.point_count + 63) // 64)
        compute_pass.end()
        self.device.queue.submit([command_encoder.finish()])
        self.current = 1 - self.current