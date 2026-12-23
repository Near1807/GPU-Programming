import math

AIR = 0.6   # air resistance per square metre of cloth, 0 = no air

THIN = {
    "cloth_mass": 2.0,
    "stiffness": (300.0, 100.0, 5.0),        # structural, shear, bend
    "damping_ratio": 0.05,
    "contact_ratio": 1.5,
    "friction": 2.5,
    "air_grip": 1,
}

THICK = {
    "cloth_mass": 20.0,
    "stiffness": (1000.0, 500.0, 1500.0),
    "damping_ratio": 0.08,
    "contact_ratio": 1.5,
    "friction": 1.5,
    "air_grip": 8,      # rough wool catches more air
}


def blend(thin: float, thick: float, fabric: float) -> float:
    """Pick a value between the thin and the thick fabric, by proportions.

    Args:
        thin: Value of the thin fabric, strictly positive.
        thick: Value of the thick fabric, strictly positive.
        fabric: Position of the slider, from 0 (thin) to 1 (thick).

    Returns:
        The blended value.
    """
    return thin * (thick / thin) ** fabric


def damping_from_ratio(ratio: float, stiffness: float, mass: float) -> float:
    """Convert a damping ratio into a damping coefficient.

    Args:
        ratio: Damping ratio; near 0 it oscillates, near 1 it does not.
        stiffness: Stiffness of the spring.
        mass: Mass of one point.

    Returns:
        The damping coefficient.
    """
    return ratio * 2.0 * math.sqrt(stiffness * mass)


def fabric_parameters(fabric: float, point_count: int, spacing: float) -> dict:
    """Compute all the simulation parameters of a fabric.

    Args:
        fabric: Position of the slider, from 0 (thin) to 1 (thick).
        point_count: Number of points of the cloth.
        spacing: Distance between two neighbour points, in metres.

    Returns:
        Dictionary with mass, stiffness, damping, collision_stiffness,
        contact_damping and friction.
    """
    cloth_mass = blend(THIN["cloth_mass"], THICK["cloth_mass"], fabric)
    mass = cloth_mass / point_count
    stiffness = tuple(blend(a, b, fabric)
                      for a, b in zip(THIN["stiffness"], THICK["stiffness"]))
    damping_ratio = blend(THIN["damping_ratio"], THICK["damping_ratio"], fabric)
    contact_ratio = blend(THIN["contact_ratio"], THICK["contact_ratio"], fabric)
    collision_stiffness = 500.0 * cloth_mass / 9.0   # follows the mass
    return {
        "mass": mass,
        "stiffness": stiffness,
        "damping": damping_from_ratio(damping_ratio, stiffness[0], mass),
        "collision_stiffness": collision_stiffness,
        "contact_damping": damping_from_ratio(contact_ratio, collision_stiffness, mass),
        "friction": blend(THIN["friction"], THICK["friction"], fabric),
        "air_drag": AIR * blend(THIN["air_grip"], THICK["air_grip"], fabric) * spacing ** 2,
    }


def stable_substeps(parameters: dict, frame_time: float = 1 / 60) -> int:
    """Choose enough time steps per frame to keep the simulation stable.

    Args:
        parameters: Result of fabric_parameters.
        frame_time: Duration of one frame, in seconds.

    Returns:
        Number of time steps per frame.
    """
    mass = parameters["mass"]
    total_stiffness = (8 * sum(parameters["stiffness"])
                       + parameters["collision_stiffness"])
    spring_speed = math.sqrt(total_stiffness / mass)
    damping_speed = (24 * parameters["damping"] + parameters["contact_damping"]) / mass
    return math.ceil(frame_time * (spring_speed + damping_speed))
