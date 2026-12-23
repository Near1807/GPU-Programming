struct CameraData {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraData;

struct VertexInput {
    @location(0) position: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) height: f32,
};

/// Places one point in the window and passes its height on.
@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip = camera.proj * camera.view * vec4<f32>(in.position, 1.0);
    out.height = in.position.y;
    return out;
}

/// Colors a pixel from dark blue (low) to light blue (high).
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let level = clamp(in.height + 0.7, 0.0, 1.0);
    let low = vec3<f32>(0.0, 0.05, 0.2);
    let high = vec3<f32>(0.6, 0.8, 1.0);
    return vec4<f32>(mix(low, high, level), 1.0);
}

/// Colors the sphere in orange, darker at the bottom.
@fragment
fn fs_sphere(in: VertexOutput) -> @location(0) vec4<f32> {
    let level = clamp(in.height + 0.7, 0.2, 1.0);
    return vec4<f32>(vec3<f32>(0.9, 0.45, 0.1) * level, 1.0);
}
