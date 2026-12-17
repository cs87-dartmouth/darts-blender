from mathutils import Matrix
import numpy as np


def convert_area_light(ctx, b_light):
    params = {}

    exposure = (
        pow(2.0, b_light.data.exposure) if hasattr(b_light.data, "exposure") else 1.0
    )

    scale_mat = Matrix.Scale(1, 4)

    # Compute area
    if b_light.data.shape == "SQUARE" or b_light.data.shape == "RECTANGLE":
        params["type"] = "quad"
        ctx.info(f"Light scale {b_light.scale.x} x {b_light.scale.y}")
        x = b_light.data.size
        y = (
            b_light.data.size_y
            if b_light.data.shape == "RECTANGLE"
            else b_light.data.size
        )
        params["size"] = [x, y]
        area = x * y

    elif b_light.data.shape == "DISK" or b_light.data.shape == "ELLIPSE":
        params["type"] = "disk"
        x = b_light.data.size
        y = (
            b_light.data.size_y
            if b_light.data.shape == "ELLIPSE"
            else b_light.data.size
        )
        area = np.pi * x * y / 4.0
        params["radius"] = x / 2.0

        scale = Matrix()
        scale[0][0] = 1
        scale[1][1] = y / x
        scale_mat = scale @ scale_mat
    else:
        raise NotImplementedError(f"Light shape: {b_light.data.shape} is not supported")

    # object transform
    flip_normal = Matrix(((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))
    params["transform"] = ctx.transform_matrix(
        b_light.matrix_world @ scale_mat @ flip_normal
    )

    # The transform scales the light, so the emitting area grows with the object scale
    world_scale = b_light.matrix_world.to_scale()
    area *= abs(world_scale.x * world_scale.y)

    # Cycles divides the power by pi to get the radiance of a Lambertian emitter, and also by the area when the
    # light's power is normalized
    conv_fac = 1.0 / np.pi
    if getattr(b_light.data, "normalize", True):
        conv_fac /= area
    params["material"] = {
        "type": "emission",
        "color": ctx.color(
            conv_fac * b_light.data.energy * b_light.data.color * exposure
        ),
    }

    return params


def convert_point_light(ctx, b_light):
    exposure = (
        pow(2.0, b_light.data.exposure) if hasattr(b_light.data, "exposure") else 1.0
    )

    if b_light.data.normalize:
        conv_fac = 1.0
    else:
        conv_fac = (
            4.0
            if b_light.data.shadow_soft_size == 0
            else 4.0 * (np.pi * pow(b_light.data.shadow_soft_size, 2))
        )  #

    params = {"type": "point light"}
    params["radius"] = b_light.data.shadow_soft_size
    params["soft falloff"] = b_light.data.use_soft_falloff
    params["transform"] = ctx.transform_matrix(b_light.matrix_world)
    params["power"] = ctx.color(
        conv_fac * b_light.data.energy * b_light.data.color * exposure
    )

    return params


def convert_sun_light(ctx, b_light):
    exposure = (
        pow(2.0, b_light.data.exposure) if hasattr(b_light.data, "exposure") else 1.0
    )

    params = {"type": "sun light"}
    params["angle"] = np.rad2deg(b_light.data.angle / 2.0)
    params["irradiance"] = ctx.color(
        b_light.data.energy * b_light.data.color * exposure
    )
    params["transform"] = ctx.transform_matrix(b_light.matrix_world)
    return params


def convert_spot_light(ctx, b_light):
    params = convert_point_light(ctx, b_light)
    params["type"] = "spot light"
    params["cutoff angle"] = np.rad2deg(b_light.data.spot_size / 2.0)
    params["cutoff blur"] = b_light.data.spot_blend

    return params


def export(ctx, b_lights):

    light_converters = {
        "AREA": convert_area_light,
        "POINT": convert_point_light,
        "SUN": convert_sun_light,
        "SPOT": convert_spot_light,
    }

    params = []
    for l in b_lights:
        try:
            ctx.info(f"Creating a '{l.data.type}' light.")
            params.append(light_converters[l.data.type](ctx, l))
        except KeyError:
            ctx.report(
                {"WARNING"},
                f"Could not export '{l.name_full}'; light type {l.data.type} is not supported.",
            )
        except NotImplementedError as err:
            ctx.report(
                {"WARNING"},
                f"Error while exporting light '{l.name_full}': {err.args[0]}.",
            )

    return params
