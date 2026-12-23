import numpy as np
from mathutils import Matrix
from collections.abc import Iterable
import os
import shutil
import sys
import bpy

try:
    import PyOpenColorIO as ocio
except ImportError:
    ocio = None

# the names of the linear Rec.709 color space in Blender's OCIO configuration
LINEAR_COLORSPACES = ("Linear Rec.709", "scene_linear")


def dummy_color(ctx):
    return ctx.color([0.0, 1.0, 0.3])


def exports_vector(ctx, socket):
    """Returns True if the Vector input `socket` is linked to a node whose export is turned on."""
    if not socket.is_linked:
        return False
    node = ctx.follow_link(socket).links[0].from_node.bl_idname
    if node in ("ShaderNodeTexCoord", "ShaderNodeUVMap"):
        return ctx.enable_coord
    if node == "ShaderNodeMapping":
        return ctx.enable_mapping
    return True


def add_vector(ctx, node, params):
    """Adds the "vector" of a procedural texture to params. Without a "vector", Darts looks up the texture at the hit
    point in world space, but Cycles uses generated coordinates if the Vector input isn't linked. If the export of
    coordinates is turned off, we leave out the "vector" and warn about nodes that look different in Cycles."""
    socket = node.inputs["Vector"]
    if exports_vector(ctx, socket):
        params["vector"] = convert_texture_node(ctx, socket)
    elif ctx.enable_coord and not socket.is_linked:
        params["vector"] = {"type": "coord", "coordinate": "generated"}
    elif not looks_up_world_space(ctx, socket):
        ctx.report(
            {"WARNING"},
            f"'{node.name}' will look different in Cycles, because your Darts code looks it up in world space. "
            "To match, link its Vector input to the Object output of a Texture Coordinate node, and keep the object "
            "at the origin without rotation or scaling.",
        )


def looks_up_world_space(ctx, socket):
    """Returns True if Cycles looks up the Vector input `socket` at the hit point in world space: the input is linked
    to object coordinates, and the objects with the current material are at the origin, unrotated and unscaled."""
    socket = ctx.follow_link(socket)
    if not socket.is_linked:
        return False
    link = socket.links[0]
    if link.from_node.bl_idname != "ShaderNodeTexCoord" or link.from_socket.identifier != "Object":
        return False
    return link.from_node.object is None and all(
        is_identity(o.matrix_world)
        for o in bpy.context.scene.objects
        if any(s.material and s.material.node_tree == socket.id_data for s in o.material_slots)
    )


def is_identity(matrix):
    """Returns True if the 4x4 matrix is the identity, up to rounding."""
    return all(abs(matrix[i][j] - (i == j)) < 1e-4 for i in range(4) for j in range(4))


def is_raw(image):
    """Returns True if Darts should read the values of the image without sRGB decoding."""
    cs = image.colorspace_settings
    return cs.is_data or cs.name in LINEAR_COLORSPACES


def needs_conversion(image):
    """Returns True if the image is in a color space that Darts doesn't read."""
    return not is_raw(image) and (image.is_float or image.colorspace_settings.name != "sRGB")


def source_path(image):
    """Returns the absolute path of the image's file."""
    return bpy.path.abspath(image.filepath, library=image.library)


def can_copy(image):
    """Returns True if the image's packed data or file holds its current pixels."""
    return not image.is_dirty and (image.packed_file is not None or os.path.isfile(source_path(image)))


def save_image(image, file_format, path, to_linear):
    """
    Writes the image to path in file_format, without modifying the image. If to_linear is True, converts the image
    to the linear Rec.709 color space first.
    """
    if not to_linear and file_format == image.file_format and can_copy(image):
        if image.packed_file is not None:
            with open(path, "wb") as f:
                f.write(image.packed_file.data)
        else:
            shutil.copyfile(source_path(image), path)
        return

    width, height = image.size
    if width * height == 0:
        raise NotImplementedError(f"Image '{image.name}' does not have any image data")
    pixels = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)

    # Blender converts a float image to the scene linear color space when it loads it, but returns the stored values
    # of a byte image
    if to_linear and not image.is_float:
        if ocio is None:
            raise NotImplementedError(
                f"Cannot convert image '{image.name}' from {image.colorspace_settings.name} without OpenColorIO"
            )
        config_path = os.environ.get("OCIO") or os.path.join(
            bpy.utils.resource_path("LOCAL"), "datafiles", "colormanagement", "config.ocio"
        )
        config = ocio.Config.CreateFromFile(config_path)
        processor = config.getProcessor(image.colorspace_settings.name, LINEAR_COLORSPACES[0])
        processor.getDefaultCPUProcessor().applyRGBA(pixels)

    out = bpy.data.images.new(
        f"{image.name}-export", width, height, alpha=True, float_buffer=image.is_float or to_linear
    )
    try:
        # Blender writes the pixels of a Non-Color image without a color transform
        out.colorspace_settings.name = "Non-Color"
        out.pixels.foreach_set(pixels)
        out.filepath_raw = path
        out.file_format = file_format
        out.save()
    finally:
        bpy.data.images.remove(out)


def export_image(ctx, image):
    """
    Writes the image to the textures folder in a format and color space that Darts reads, and returns its path
    relative to the scene file.

    image : The Blender Image object
    """
    if image is None:
        raise NotImplementedError("Image texture node does not have an image")

    texture_exts = {
        "BMP": ".bmp",
        "HDR": ".hdr",
        "JPEG": ".jpg",
        "PNG": ".png",
        "OPEN_EXR": ".exr",
        "OPEN_EXR_MULTILAYER": ".exr",
        "TARGA": ".tga",
        "TARGA_RAW": ".tga",
    }

    # a float image that we write from its pixels keeps its precision only in a float format
    float_formats = ("HDR", "OPEN_EXR", "OPEN_EXR_MULTILAYER")
    convert = needs_conversion(image)
    if convert:
        file_format = "OPEN_EXR"
    elif image.file_format in texture_exts and (
        can_copy(image) or not image.is_float or image.file_format in float_formats
    ):
        file_format = image.file_format
    else:
        file_format = "OPEN_EXR" if image.is_float else "PNG"

    if convert:
        ctx.info(
            f"Converting image '{image.name}' from {image.colorspace_settings.name} to a {LINEAR_COLORSPACES[0]} EXR."
        )
    elif file_format != image.file_format:
        ctx.info(f"Converting image '{image.name}' from {image.file_format} to {file_format}.")

    original_name = os.path.basename(image.filepath)
    # Try to remove extensions from names of packed files to avoid stuff like 'Image.png.001.png'
    if original_name != "" and image.name.startswith(original_name):
        base_name, _ = os.path.splitext(original_name)
        name = image.name.replace(original_name, base_name, 1)  # Remove the extension
        name += texture_exts[file_format]
    else:
        name = f"{image.name}{texture_exts[file_format]}"
    if ctx.write_texture_files:
        textures_folder = os.path.join(ctx.directory, "textures")
        os.makedirs(textures_folder, exist_ok=True)
        target_path = os.path.join(textures_folder, name)
        save_image(image, file_format, target_path, convert)
    return f"textures/{name}"


def convert_image_texture_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeTexImage.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/textures/image.html
    """
    node = out_socket.node
    params = {
        "type": "image",
        "filename": export_image(ctx, node.image),
        "interpolation": node.interpolation.lower(),
        "projection": node.projection.lower(),
        "projection blend": node.projection_blend,
    }

    if is_raw(node.image):
        params["raw"] = True

    if out_socket.identifier == "Color":
        params["output"] = "color"
    elif out_socket.identifier == "Alpha":
        params["output"] = "alpha"
    else:
        raise NotImplementedError(
            f"Unrecognized output socket '{out_socket.name}' on image texture node"
        )

    if node.extension == "CLIP":
        ctx.report(
            {"WARNING"},
            f"'CLIP' extension mode behaves differently in Blender than in Darts.",
        )
    modes = {"REPEAT": "repeat", "EXTEND": "clamp", "CLIP": "black", "MIRROR": "mirror"}
    params["wrap mode x"] = params["wrap mode y"] = modes[node.extension]

    if exports_vector(ctx, node.inputs["Vector"]):
        params["vector"] = convert_texture_node(ctx, node.inputs["Vector"])

    return params


def convert_environment_texture_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeTexEnvironment.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/textures/environment.html
    """
    node = out_socket.node
    params = {
        "type": "envmap",
        "filename": export_image(ctx, node.image),
        "output": "color",
        "interpolation": node.interpolation.lower(),
    }

    if is_raw(node.image):
        params["raw"] = True

    if node.projection != "EQUIRECTANGULAR":
        ctx.report(
            {"WARNING"},
            f"Darts only supports 'EQUIRECTANGULAR' envmaps. Ignoring {node.projection}.",
        )

    if exports_vector(ctx, node.inputs["Vector"]):
        params["vector"] = convert_texture_node(ctx, node.inputs["Vector"])

    return params


def convert_checker_texture_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeTexChecker.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/textures/checker.html
    """
    if not ctx.enable_checker:
        return dummy_color(ctx)

    node = out_socket.node
    if node.inputs["Scale"].is_linked:
        raise NotImplementedError("Textured 'Scale' values are not supported")
    params = {
        "type": "checker",
        "scale": convert_texture_node(ctx, node.inputs["Scale"]),
        "color1": convert_texture_node(ctx, node.inputs["Color1"]),
        "color2": convert_texture_node(ctx, node.inputs["Color2"]),
    }

    add_vector(ctx, node, params)

    return params


def convert_brick_texture_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeTexBrick.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/textures/brick.html
    """
    if not ctx.enable_brick:
        return dummy_color(ctx)

    node = out_socket.node
    params = {
        "type": "brick",
        "offset": node.offset,
        "offset frequency": node.offset_frequency,
        "squash": node.squash,
        "squash frequency": node.squash_frequency,
        "color1": convert_texture_node(ctx, node.inputs["Color1"]),
        "color2": convert_texture_node(ctx, node.inputs["Color2"]),
        "mortar": convert_texture_node(ctx, node.inputs["Mortar"]),
        "scale": convert_texture_node(ctx, node.inputs["Scale"]),
        "mortar size": convert_texture_node(ctx, node.inputs["Mortar Size"]),
        "mortar smooth": convert_texture_node(ctx, node.inputs["Mortar Smooth"]),
        "bias": convert_texture_node(ctx, node.inputs["Bias"]),
        "brick width": convert_texture_node(ctx, node.inputs["Brick Width"]),
        "row height": convert_texture_node(ctx, node.inputs["Row Height"]),
        "output": "float" if out_socket.identifier == "Fac" else "color",
    }

    add_vector(ctx, node, params)

    return params


def convert_wave_texture_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeTexWave.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/textures/wave.html
    """
    if not ctx.enable_wave:
        return ctx.color(0.5)

    node = out_socket.node
    profiles = {"SIN": "sine", "SAW": "saw", "TRI": "triangle"}
    params = {
        "type": "wave",
        "wave type": node.wave_type.lower(),
        "direction": (
            node.bands_direction.lower()
            if node.wave_type == "BANDS"
            else node.rings_direction.lower()
        ),
        "scale": convert_texture_node(ctx, node.inputs["Scale"]),
        "distortion": convert_texture_node(ctx, node.inputs["Distortion"]),
        "detail": convert_texture_node(ctx, node.inputs["Detail"]),
        "detail scale": convert_texture_node(ctx, node.inputs["Detail Scale"]),
        "detail roughness": convert_texture_node(ctx, node.inputs["Detail Roughness"]),
        "phase offset": convert_texture_node(ctx, node.inputs["Phase Offset"]),
    }
    # assignment 3 requires only the sine profile, which darts uses by default
    if node.wave_profile != "SIN":
        params["profile"] = profiles[node.wave_profile]

    add_vector(ctx, node, params)

    return params


def convert_white_noise_texture_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeTexWhiteNoise.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/textures/white_noise.html
    """

    node = out_socket.node
    dimensions = {"1D": 1, "2D": 2, "3D": 3, "4D": 4}
    dims = dimensions[node.noise_dimensions]
    params = {
        "type": "white noise",
        "dimensions": dims,
        "output": "float" if out_socket.identifier == "Value" else "color",
    }

    if dims == 1 or dims == 4:
        params["w"] = convert_texture_node(ctx, node.inputs["W"])

    if dims != 1:
        add_vector(ctx, node, params)

    return params


def convert_gabor_texture_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeTexGabor.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/textures/gabor.html
    """
    node = out_socket.node
    dims = 2 if node.gabor_type == "2D" else 3
    params = {
        "type": "gabor",
        "scale": convert_texture_node(ctx, node.inputs["Scale"]),
        "frequency": convert_texture_node(ctx, node.inputs["Frequency"]),
        "anisotropy": convert_texture_node(ctx, node.inputs["Anisotropy"]),
        "orientation": convert_texture_node(ctx, node.inputs[f"Orientation {dims}D"]),
        "dimensions": dims,
        "output": out_socket.identifier.lower(),
    }

    add_vector(ctx, node, params)

    return params


def convert_noise_texture_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeTexNoise.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/textures/noise.html
    """
    if not ctx.enable_noise:
        return ctx.color(0.5)

    node = out_socket.node
    noise_types = {
        "FBM": "fbm",
        "MULTIFRACTAL": "multifractal",
        "HYBRID_MULTIFRACTAL": "hybrid multifractal",
        "RIDGED_MULTIFRACTAL": "ridged multifractal",
        "HETERO_TERRAIN": "hetero terrain",
    }
    dimensions = {"1D": 1, "2D": 2, "3D": 3, "4D": 4}
    dims = dimensions[node.noise_dimensions]
    params = {
        "type": "noise",
        "scale": convert_texture_node(ctx, node.inputs["Scale"]),
        "detail": convert_texture_node(ctx, node.inputs["Detail"]),
        "roughness": convert_texture_node(ctx, node.inputs["Roughness"]),
        "lacunarity": convert_texture_node(ctx, node.inputs["Lacunarity"]),
        "normalize": node.normalize,
        "output": "float" if out_socket.identifier == "Fac" else "color",
    }

    # as with the noise type, we write the distortion and the dimensions only when they differ from darts' defaults,
    # which assignment 3 doesn't require
    distortion = node.inputs["Distortion"]
    if distortion.is_linked or distortion.default_value != 0:
        params["distortion"] = convert_texture_node(ctx, distortion)
    if dims != 3:
        params["dimensions"] = dims
    if node.noise_type != "FBM":
        params["noise type"] = noise_types[node.noise_type]
    if node.noise_type in ("HYBRID_MULTIFRACTAL", "RIDGED_MULTIFRACTAL", "HETERO_TERRAIN"):
        params["offset"] = convert_texture_node(ctx, node.inputs["Offset"])
    if node.noise_type in ("HYBRID_MULTIFRACTAL", "RIDGED_MULTIFRACTAL"):
        params["gain"] = convert_texture_node(ctx, node.inputs["Gain"])

    if dims == 1 or dims == 4:
        params["w"] = convert_texture_node(ctx, node.inputs["W"])

    if dims != 1:
        add_vector(ctx, node, params)

    return params


def convert_voronoi_texture_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeTexVoronoi.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/textures/voronoi.html
    """
    if not ctx.enable_voronoi:
        return ctx.color(0.5)

    node = out_socket.node
    dimensions = {"1D": 1, "2D": 2, "3D": 3, "4D": 4}
    dims = dimensions[node.voronoi_dimensions]
    params = {
        "type": "voronoi",
        "scale": convert_texture_node(ctx, node.inputs["Scale"]),
        "randomness": convert_texture_node(ctx, node.inputs["Randomness"]),
        "dimensions": dims,
        "feature": node.feature.lower().replace("_", " "),
        "distance": node.distance.lower(),
        "output": out_socket.identifier.lower(),
    }

    if params["feature"] == "smooth f1":
        params["smoothness"] = convert_texture_node(ctx, node.inputs["Smoothness"])

    if params["distance"] == "minkowski" and dims != 1:
        params["exponent"] = convert_texture_node(ctx, node.inputs["Exponent"])

    if params["feature"] in ("f1", "f2", "smooth f1", "distance to edge"):
        params["detail"] = convert_texture_node(ctx, node.inputs["Detail"])
        params["roughness"] = convert_texture_node(ctx, node.inputs["Roughness"])
        params["lacunarity"] = convert_texture_node(ctx, node.inputs["Lacunarity"])
        params["normalize"] = node.normalize

    if dims == 1 or dims == 4:
        params["w"] = convert_texture_node(ctx, node.inputs["W"])

    if dims != 1:
        add_vector(ctx, node, params)

    return params


def convert_layer_weight_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeLayerWeight.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/input/layer_weight.html
    """
    if not ctx.enable_layer_weight:
        return ctx.color(0.5)

    node = out_socket.node
    if out_socket.identifier == "Fresnel":
        if node.inputs["Blend"].is_linked:
            ctx.report(
                {"WARNING"},
                "Textured Blend values for Fresnel are not currently supported in Darts. Using the default value instead.",
            )
        return {
            "type": "fresnel",
            "ior": 1.0 / max(1.0 - node.inputs["Blend"].default_value, 1e-5),
        }
    elif out_socket.identifier == "Facing":
        return {
            "type": "facing",
            "blend": convert_texture_node(ctx, node.inputs["Blend"]),
        }
    else:
        raise NotImplementedError(
            "Unsupported Layer Weight type, expecting either 'Fresnel' or 'Facing'"
        )


def convert_mix_rgb_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeMixRGB.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/color/mix.html
    """
    if not ctx.enable_mix_rgb:
        return dummy_color(ctx)

    node = out_socket.node
    return {
        "type": "mix",
        "blend type": node.blend_type.lower().replace("_", " "),
        "clamp result": node.use_clamp,
        "factor": convert_texture_node(ctx, node.inputs["Fac"]),
        "a": convert_texture_node(ctx, node.inputs["Color1"]),
        "b": convert_texture_node(ctx, node.inputs["Color2"]),
    }


def convert_mix_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeMix.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/converter/mix.html
    """
    if not ctx.enable_mix_node:
        return dummy_color(ctx)

    node = out_socket.node

    # the node has one set of input sockets per data type, which share their
    # names, so we look them up by identifier
    suffixes = {"FLOAT": "Float", "VECTOR": "Vector", "RGBA": "Color"}
    if node.data_type not in suffixes:
        raise NotImplementedError(
            f"Mix nodes of type '{node.data_type}' are not supported in Darts"
        )
    if node.data_type == "VECTOR" and node.factor_mode == "NON_UNIFORM":
        raise NotImplementedError(
            "Mix nodes with a non-uniform factor are not supported in Darts"
        )
    inputs = {s.identifier: s for s in node.inputs}
    suffix = suffixes[node.data_type]

    # Blender applies the blend type and result clamping only to colors
    is_color = node.data_type == "RGBA"
    return {
        "type": "mix",
        "blend type": node.blend_type.lower().replace("_", " ") if is_color else "mix",
        "clamp factor": node.clamp_factor,
        "clamp result": node.clamp_result and is_color,
        "factor": convert_texture_node(ctx, inputs["Factor_Float"]),
        "a": convert_texture_node(ctx, inputs[f"A_{suffix}"]),
        "b": convert_texture_node(ctx, inputs[f"B_{suffix}"]),
    }


def convert_clamp_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeClamp.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/converter/clamp.html
    """
    if not ctx.enable_clamp:
        return dummy_color(ctx)

    node = out_socket.node
    return {
        "type": "clamp",
        "clamp type": node.clamp_type.lower(),
        "value": convert_texture_node(ctx, node.inputs["Value"]),
        "min": convert_texture_node(ctx, node.inputs["Min"]),
        "max": convert_texture_node(ctx, node.inputs["Max"]),
    }


def convert_fresnel_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeFresnel.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/input/fresnel.html
    """
    if not ctx.enable_fresnel:
        return ctx.color(0.5)

    node = out_socket.node
    if node.inputs["IOR"].is_linked:
        ctx.report(
            {"WARNING"},
            "Textured IOR values are not supported in Darts. Using the default value instead.",
        )

    return {"type": "fresnel", "ior": node.inputs["IOR"].default_value}


def convert_rgb_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeRGB.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/input/rgb.html
    """
    node = out_socket.node
    return ctx.color(node.color)


def convert_blackbody_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeBlackbody.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/converter/blackbody.html
    """
    if not ctx.enable_blackbody:
        return dummy_color(ctx)

    node = out_socket.node
    return {
        "type": "blackbody",
        "temperature": convert_texture_node(ctx, node.inputs["Temperature"]),
    }


def convert_wavelength_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeWavelength.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/converter/wavelength.html
    """
    if not ctx.enable_wavelength:
        return dummy_color(ctx)

    node = out_socket.node
    return {
        "type": "wavelength",
        "wavelength": convert_texture_node(ctx, node.inputs["Wavelength"]),
    }


def convert_coord_texture_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeTexCoord.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/input/texture_coordinate.html
    """
    if not ctx.enable_coord:
        return dummy_color(ctx)

    node = out_socket.node

    if node.object is not None:
        ctx.report(
            {"WARNING"},
            "Darts does not currently support texture coordinates from other objects. Ignoring.",
        )

    return {"type": "coord", "coordinate": out_socket.identifier.lower()}


def convert_uv_map_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeUVMap.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/input/uv_map.html
    """
    if not ctx.enable_coord:
        return dummy_color(ctx)

    node = out_socket.node

    return {"type": "coord", "coordinate": "uv"}


def convert_mapping_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeMapping.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/vector/mapping.html
    """
    if not ctx.enable_mapping:
        # skip the node, as if its input were connected to its output
        return convert_texture_node(ctx, out_socket.node.inputs["Vector"])

    node = out_socket.node

    params = {"type": "mapping", "vector type": node.vector_type.lower()}
    ctx.info(f"Writing '{params['vector type']}' mapping node.")

    if (
        node.inputs["Location"].is_linked
        or node.inputs["Rotation"].is_linked
        or node.inputs["Scale"].is_linked
    ):
        raise NotImplementedError(
            "Location, Rotation, and Scale inputs shouldn't be linked"
        )

    params["transform"] = ctx.LRS_matrix(
        node.inputs["Location"].default_value,
        node.inputs["Rotation"].default_value,
        node.inputs["Scale"].default_value,
    )

    if exports_vector(ctx, node.inputs["Vector"]):
        params["vector"] = convert_texture_node(ctx, node.inputs["Vector"])

    return params


def convert_wireframe_texture_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeWireframe.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/input/wireframe.html
    """
    if not ctx.enable_wireframe:
        return dummy_color(ctx)

    node = out_socket.node
    return {
        "type": "wireframe",
        "size": convert_texture_node(ctx, node.inputs["Size"]),
        "pixel size": node.use_pixel_size,
    }


def convert_light_path_texture_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeLightPath.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/input/light_path.html
    """

    return {"type": "light path", "output": out_socket.identifier.lower()}


def convert_color_attrib_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeVertexColor.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/input/vertex_color.html
    """

    node = out_socket.node
    return {
        "type": "vertex colors",
    }


def convert_val_to_rgb_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeValToRGB.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/converter/color_ramp.html
    """
    if not ctx.enable_color_ramp:
        return dummy_color(ctx)

    node = out_socket.node
    return {
        "type": "color ramp",
        "factor": convert_texture_node(ctx, node.inputs["Fac"]),
        "color mode": node.color_ramp.color_mode.lower(),
        "interpolation": node.color_ramp.interpolation.lower().replace("_", "-"),
        "hue interpolation": node.color_ramp.hue_interpolation.lower(),
        "elements": [
            {
                "position": e.position,
                "color": ctx.color(e.color),
                "alpha": e.alpha,
            }
            for e in node.color_ramp.elements
        ],
        "output": "float" if out_socket.identifier == "Alpha" else "color",
    }


def convert_separate_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeSeparateXYZ.html
                https://docs.blender.org/api/latest/bpy.types.ShaderNodeSeparateColor.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/converter/separate_xyz.html
               https://docs.blender.org/manual/en/latest/render/shader_nodes/converter/separate_color.html
    """
    if not ctx.enable_separate:
        return dummy_color(ctx)

    node = out_socket.node
    if node.bl_idname == "ShaderNodeSeparateXYZ":
        input, mode = node.inputs["Vector"], "xyz"
    else:
        input, mode = node.inputs["Color"], node.mode.lower()
    return {
        "type": "separate",
        "input": convert_texture_node(ctx, input),
        "mode": mode,
        "component": out_socket.identifier.lower(),
    }


def convert_gradient_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeTexGradient.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/textures/gradient.html
    """
    if not ctx.enable_gradient:
        return dummy_color(ctx)

    node = out_socket.node
    return {
        "type": "gradient",
        "vector": convert_texture_node(ctx, node.inputs["Vector"]),
        "gradient type": node.gradient_type.lower().replace("_", " "),
    }


def convert_math_node(ctx, out_socket):
    """
    Python API: https://docs.blender.org/api/latest/bpy.types.ShaderNodeMath.html
    User docs: https://docs.blender.org/manual/en/latest/render/shader_nodes/converter/math.html
    """
    if not ctx.enable_math:
        return dummy_color(ctx)

    node = out_socket.node
    params = {
        "type": "math",
        "operation": node.operation.lower().replace("_", " "),
        "clamp": node.use_clamp,
    }

    if len(node.inputs) > 0:
        params["a"] = convert_texture_node(ctx, node.inputs[0])
    if len(node.inputs) > 1:
        params["b"] = convert_texture_node(ctx, node.inputs[1])
    if len(node.inputs) > 2:
        params["c"] = convert_texture_node(ctx, node.inputs[2])

    return params


def scale_texture(params, factor):
    """
    Returns the converted texture params multiplied by factor.
    """
    if factor == 1.0:
        return params
    if isinstance(params, (int, float)):
        return params * factor
    if isinstance(params, list):
        return [x * factor for x in params]
    if params.get("type") in ["image", "envmap"]:
        params["strength"] = params.get("strength", 1.0) * factor
        return params
    # a multiply blend with factor 1 scales any other texture
    return {"type": "mix", "blend type": "multiply", "factor": 1.0, "a": params, "b": factor}


def convert_texture_node(ctx, socket):
    texture_converters = {
        "ShaderNodeBlackbody": convert_blackbody_node,
        "ShaderNodeTexBrick": convert_brick_texture_node,
        "ShaderNodeClamp": convert_clamp_node,
        "ShaderNodeTexChecker": convert_checker_texture_node,
        "ShaderNodeTexCoord": convert_coord_texture_node,
        "ShaderNodeUVMap": convert_uv_map_node,
        "ShaderNodeTexEnvironment": convert_environment_texture_node,
        "ShaderNodeTexGabor": convert_gabor_texture_node,
        "ShaderNodeMapping": convert_mapping_node,
        "ShaderNodeFresnel": convert_fresnel_node,
        "ShaderNodeTexImage": convert_image_texture_node,
        "ShaderNodeLayerWeight": convert_layer_weight_node,
        "ShaderNodeMixRGB": convert_mix_rgb_node,
        "ShaderNodeMix": convert_mix_node,
        "ShaderNodeTexNoise": convert_noise_texture_node,
        "ShaderNodeRGB": convert_rgb_node,
        "ShaderNodeTexVoronoi": convert_voronoi_texture_node,
        "ShaderNodeTexWave": convert_wave_texture_node,
        "ShaderNodeWavelength": convert_wavelength_node,
        "ShaderNodeTexWhiteNoise": convert_white_noise_texture_node,
        "ShaderNodeWireframe": convert_wireframe_texture_node,
        "ShaderNodeLightPath": convert_light_path_texture_node,
        "ShaderNodeVertexColor": convert_color_attrib_node,
        "ShaderNodeValToRGB": convert_val_to_rgb_node,
        "ShaderNodeSeparateXYZ": convert_separate_node,
        "ShaderNodeSeparateColor": convert_separate_node,
        "ShaderNodeTexGradient": convert_gradient_node,
        "ShaderNodeMath": convert_math_node,
    }

    params = None
    if socket.is_linked:
        s = ctx.follow_link(socket)
        node = s.links[0].from_node
        from_socket = s.links[0].from_socket

        if node.bl_idname in texture_converters:
            ctx.info(f"Converting a '{node.bl_idname}' Blender shader node.")
            params = texture_converters[node.bl_idname](ctx, from_socket)
            if params and isinstance(params, Iterable) and "type" in params:
                ctx.info(f"  Created a '{params['type']}' texture.")
        else:
            raise NotImplementedError(
                f"Shader node type {node.bl_idname} is not supported"
            )
    else:
        params = ctx.color(socket.default_value)

    return params


def convert_background(ctx, surface_node):
    """
    Converts the Background or Emission node connected to the world output. Constant colors and environment maps are
    supported.
    """
    if surface_node.bl_idname not in ["ShaderNodeBackground", "ShaderNodeEmission"]:
        raise NotImplementedError(
            f"Only Background and Emission nodes are supported as final nodes for background export, got '{surface_node.name}'"
        )

    if surface_node.inputs["Strength"].is_linked:
        raise NotImplementedError("Only default emitter 'Strength' value is supported")

    strength = surface_node.inputs["Strength"].default_value
    if strength == 0:  # Don't add an emitter if it emits nothing
        ctx.info("Ignoring envmap with zero strength.")
        return 0

    color = scale_texture(convert_texture_node(ctx, surface_node.inputs["Color"]), strength)
    return {"type": "background", "color": color}
