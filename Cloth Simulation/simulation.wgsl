struct Params {
    gravity: vec3<f32>,
    mass: f32,
    dt: f32,
    spacing: f32,
    k_structural: f32,
    k_shear: f32,
    k_bend: f32,
    damping: f32,
    k_collision: f32,
    sphere_radius: f32,
    sphere_center: vec3<f32>,
    friction: f32,
    contact_damping: f32,
    air_drag: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> positions_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> velocities_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> positions_out: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> velocities_out: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> springs: array<i32>;


/// Force of one spring on the point p (Hooke's law).
/// p: position of the point, q: position of the neighbour,
/// rest: rest length of the spring, k: stiffness.
/// Returns the force applied to p.
fn spring_force(p: vec3<f32>, q: vec3<f32>, rest: f32, k: f32) -> vec3<f32> {
    let d = q - p;
    let len = length(d);
    let direction = d / len;
    return k * (len - rest) * direction;
}

/// Damping force of one spring on the point p.
/// p, q: positions of the point and its neighbour.
/// vp, vq: their velocities.
/// Returns the force applied to p, opposing the change of length.
fn damping_force(p: vec3<f32>, q: vec3<f32>, vp: vec3<f32>, vq: vec3<f32>) -> vec3<f32> {
    let direction = normalize(q - p);
    let extension_speed = dot(vq - vp, direction);
    return params.damping * extension_speed * direction;
}

/// Elastic force pushing the point p out of the sphere.
/// Returns zero when p is outside the sphere.
fn collision_force(p: vec3<f32>) -> vec3<f32> {
    let from_center = p - params.sphere_center;
    let depth = params.sphere_radius - length(from_center);
    if (depth <= 0.0) { return vec3<f32>(0.0); }
    return params.k_collision * depth * normalize(from_center);
}

/// Friction of the sphere on a point in contact.
/// p: position of the point. resultant: sum of gravity, springs and damping.
/// Returns a force along the surface, or zero without contact.
fn friction_force(p: vec3<f32>, resultant: vec3<f32>) -> vec3<f32> {
    let offset = p - params.sphere_center;
    if (length(offset) >= params.sphere_radius) {
        return vec3<f32>(0.0);
    }
    let unit_n = normalize(offset);
    let r_n = dot(resultant, unit_n) * unit_n;   // normal component
    let r_t = resultant - r_n;                   // tangential component
    let size_t = length(r_t);
    if (size_t < 0.000001) {
        return vec3<f32>(0.0);
    }
    return -min(size_t, params.friction * length(r_n)) * (r_t / size_t);
}

/// Energy lost by a point in contact with the sphere.
/// p: position of the point. v: its velocity.
/// Returns a force against the normal velocity, or zero without contact.
fn contact_damping_force(p: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let offset = p - params.sphere_center;
    if (length(offset) >= params.sphere_radius) {
        return vec3<f32>(0.0);
    }
    let unit_n = normalize(offset);
    return -params.contact_damping * dot(v, unit_n) * unit_n;
}

/// Unit vector perpendicular to the cloth at point i.
/// Uses the four structural neighbours; a missing one is replaced by the point itself.
fn point_normal(i: u32) -> vec3<f32> {
    var around: array<vec3<f32>, 4>;   // previous row, next row, previous col, next col
    for (var k = 0u; k < 4u; k++) {
        let j = springs[12u * i + k];
        around[k] = positions_in[i].xyz;
        if (j >= 0) {
            around[k] = positions_in[j].xyz;
        }
    }
    let n = cross(around[1] - around[0], around[3] - around[2]);
    if (length(n) < 0.000001) {
        return vec3<f32>(0.0);
    }
    return normalize(n);
}

/// Air resistance on a point, growing with the square of the normal speed.
/// v: velocity of the point. unit_n: normal of the cloth at this point.
fn air_force(v: vec3<f32>, unit_n: vec3<f32>) -> vec3<f32> {
    let speed_n = dot(v, unit_n);
    return -params.air_drag * abs(speed_n) * speed_n * unit_n;
}

/// Rest length of the spring in slot n (0-3 structural, 4-7 shear, 8-11 bend).
fn spring_rest(n: u32) -> f32 {
    if (n < 4u) { return params.spacing; }
    if (n < 8u) { return params.spacing * sqrt(2.0); }
    return 2.0 * params.spacing;
}

/// Stiffness of the spring in slot n (0-3 structural, 4-7 shear, 8-11 bend).
fn spring_stiffness(n: u32) -> f32 {
    if (n < 4u) { return params.k_structural; }
    if (n < 8u) { return params.k_shear; }
    return params.k_bend;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&positions_in)) {
        return;
    }
    var force = params.mass * params.gravity;
    let p = positions_in[i].xyz;
    let vp = velocities_in[i].xyz;
    for (var n = 0u; n < 12u; n++) {
        let j = springs[12u * i + n];
        if (j < 0) { continue; }
        force += spring_force(p, positions_in[j].xyz, spring_rest(n), spring_stiffness(n));
        force += damping_force(p, positions_in[j].xyz, vp, velocities_in[j].xyz);
    }
    force += friction_force(p, force);
    force += collision_force(p);
    force += contact_damping_force(p, vp);
    force += air_force(vp, point_normal(i));
    let acceleration = force / params.mass;
    let velocity = velocities_in[i].xyz + params.dt * acceleration;
    let position = positions_in[i].xyz + params.dt * velocity;

    positions_out[i] = vec4<f32>(position, 0.0);
    velocities_out[i] = vec4<f32>(velocity, 0.0);
}