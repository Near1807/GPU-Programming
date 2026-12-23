import numpy as np
import wgpu
from points_management import create_sphere_positions, create_triangles


def create_mesh_buffers(device: wgpu.GPUDevice, positions: np.ndarray,
                        triangles: np.ndarray) -> tuple:
    """Copy the points and triangles of a mesh to the GPU.

    Args:
        device: Connection to the GPU.
        positions: Array of points, one per line: x, y, z, 0.
        triangles: Flat array of point indices, in uint32.

    Returns:
        The vertex buffer and the index buffer.
    """
    vertex_buffer = device.create_buffer_with_data(
        data=positions, usage=wgpu.BufferUsage.VERTEX
    )
    index_buffer = device.create_buffer_with_data(
        data=triangles, usage=wgpu.BufferUsage.INDEX
    )
    return vertex_buffer, index_buffer


def load_shader_module(device: wgpu.GPUDevice, path: str) -> wgpu.GPUShaderModule:
    """Read a WGSL file and compile it on the GPU.

    Args:
        device: Connection to the GPU.
        path: Path of the WGSL file.

    Returns:
        The compiled shader module.
    """
    with open(path) as file:
        source = file.read()
    return device.create_shader_module(code=source)


def create_camera_resources(device: wgpu.GPUDevice) -> tuple:
    """Create the GPU objects that give the camera matrices to the shader.

    Args:
        device: Connection to the GPU.

    Returns:
        The uniform buffer, the bind group layout and the bind group.
    """
    buffer = device.create_buffer(
        size=2 * 4 * 4 * 4,
        usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
    )
    layout = device.create_bind_group_layout(
        entries=[
            {
                "binding": 0,
                "visibility": wgpu.ShaderStage.VERTEX,
                "buffer": {"type": wgpu.BufferBindingType.uniform},
            },
        ]
    )
    bind_group = device.create_bind_group(
        layout=layout,
        entries=[{"binding": 0, "resource": {"buffer": buffer}}],
    )
    return buffer, layout, bind_group


def write_camera(device: wgpu.GPUDevice, buffer: wgpu.GPUBuffer, camera) -> None:
    """Send the current camera matrices to the GPU.

    Args:
        device: Connection to the GPU.
        buffer: Uniform buffer of the camera.
        camera: Camera that provides the view and projection matrices.

    Returns:
        None. The buffer content is replaced.
    """
    data = camera.view_matrix().T.tobytes() + camera.projection_matrix().T.tobytes()
    device.queue.write_buffer(buffer, 0, data)


def create_render_pipeline(device: wgpu.GPUDevice, shader_module: wgpu.GPUShaderModule,
                           camera_layout: wgpu.GPUBindGroupLayout,
                           texture_format: str,
                           fragment_entry: str = "fs_main") -> wgpu.GPURenderPipeline:
    """Create the render pipeline that draws the cloth triangles.

    Args:
        device: Connection to the GPU.
        shader_module: Compiled shader with vs_main and fs_main.
        camera_layout: Bind group layout of the camera.
        texture_format: Pixel format of the window.
        fragment_entry: Name of the fragment shader function.

    Returns:
        The render pipeline.
    """
    vertex_descriptor = {
        "array_stride": 4 * 4,
        "step_mode": wgpu.VertexStepMode.vertex,
        "attributes": [
            {"format": wgpu.VertexFormat.float32x3, "offset": 0, "shader_location": 0},
        ],
    }
    return device.create_render_pipeline(
        layout=device.create_pipeline_layout(bind_group_layouts=[camera_layout]),
        vertex={"module": shader_module, "entry_point": "vs_main",
                "buffers": [vertex_descriptor]},
        primitive={"topology": wgpu.PrimitiveTopology.triangle_list,
                   "front_face": wgpu.FrontFace.ccw,
                   "cull_mode": wgpu.CullMode.none},
        depth_stencil={"format": wgpu.TextureFormat.depth32float,
                       "depth_write_enabled": True,
                       "depth_compare": wgpu.CompareFunction.less},
        fragment={"module": shader_module, "entry_point": fragment_entry,
                  "targets": [{"format": texture_format}]},
    )


class Renderer:
    """Everything needed to draw the cloth."""

    def __init__(self, device: wgpu.GPUDevice, texture_format: str, cloth,
                 sphere_center: tuple, sphere_radius: float):
        """Create once all the GPU objects used for drawing.

        Args:
            device: Connection to the GPU.
            texture_format: Pixel format of the window.
            cloth: Cloth that provides positions and triangles.
            sphere_center: Centre of the sphere (x, y, z).
            sphere_radius: Radius of the sphere.
        """
        self.device = device
        self.index_count = cloth.triangles.size
        self.vertex_buffer, self.index_buffer = create_mesh_buffers(
            device, cloth.positions, cloth.triangles
        )
        self.camera_buffer, camera_layout, self.camera_bind_group = (
            create_camera_resources(device)
        )
        shader_module = load_shader_module(device, "render.wgsl")
        self.pipeline = create_render_pipeline(
            device, shader_module, camera_layout, texture_format
        )
        self.depth_texture = None

        sphere_positions = create_sphere_positions(sphere_center, 0.97 * sphere_radius, 30, 40)
        sphere_triangles = create_triangles(30, 40)
        self.sphere_index_count = sphere_triangles.size
        self.sphere_vertex_buffer, self.sphere_index_buffer = create_mesh_buffers(
            device, sphere_positions, sphere_triangles
        )
        self.sphere_pipeline = create_render_pipeline(
            device, shader_module, camera_layout, texture_format, "fs_sphere"
        )

    def draw(self, screen_texture: wgpu.GPUTexture, camera,
             positions: wgpu.GPUBuffer) -> None:
        """Draw one image of the cloth.

        Args:
            positions: Vertex buffer holding the current positions.
            screen_texture: Texture of the window for this frame.
            camera: Camera used to look at the scene.

        Returns:
            None. The commands are sent to the GPU.
        """
        if self.depth_texture is None or self.depth_texture.size != screen_texture.size:
            self.depth_texture = self.device.create_texture(
                size=screen_texture.size,
                format=wgpu.TextureFormat.depth32float,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
            )
        write_camera(self.device, self.camera_buffer, camera)
        command_encoder = self.device.create_command_encoder()
        render_pass = command_encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": screen_texture.create_view(),
                    "resolve_target": None,
                    "clear_value": (0.3, 0.3, 0.3, 1.0),
                    "load_op": wgpu.LoadOp.clear,
                    "store_op": wgpu.StoreOp.store,
                }
            ],
            depth_stencil_attachment={
                "view": self.depth_texture.create_view(),
                "depth_clear_value": 1.0,
                "depth_load_op": wgpu.LoadOp.clear,
                "depth_store_op": wgpu.StoreOp.store,
            },
        )
        render_pass.set_pipeline(self.pipeline)
        render_pass.set_bind_group(0, self.camera_bind_group)
        render_pass.set_vertex_buffer(0, positions)
        render_pass.set_index_buffer(self.index_buffer, wgpu.IndexFormat.uint32)
        render_pass.draw_indexed(self.index_count)
        render_pass.set_pipeline(self.sphere_pipeline)
        render_pass.set_bind_group(0, self.camera_bind_group)
        render_pass.set_vertex_buffer(0, self.sphere_vertex_buffer)
        render_pass.set_index_buffer(self.sphere_index_buffer, wgpu.IndexFormat.uint32)
        render_pass.draw_indexed(self.sphere_index_count)
        render_pass.end()
        self.device.queue.submit([command_encoder.finish()])
