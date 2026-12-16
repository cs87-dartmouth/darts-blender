import os
import bpy
import numpy as np

def write_obj(ctx, obj_name, apply_transform):
    """Export meshes to "meshes/" and then point to them in the scene file"""

    relative_path = os.path.join("meshes", obj_name + ".obj")

    # skip if we've already exported this object
    obj_id = f"obj-{relative_path}"
    if obj_id in ctx.already_exported.keys():
        ctx.report({"WARNING"}, f"Exporting OBJ file '{relative_path}' again!")

    if ctx.write_obj_files:
        ctx.info(f"  Writing '{relative_path}'.")
        options = {}
        if not apply_transform:
            # only Blender 5.0 and later have this option; see export()
            options["apply_transform"] = False
        bpy.ops.wm.obj_export(
            filepath=os.path.join(ctx.directory, relative_path),
            export_selected_objects=True,
            export_eval_mode="DAG_EVAL_RENDER",
            apply_modifiers=True,
            export_normals=True,
            export_colors=True,
            export_uv=True,
            export_materials=ctx.material_mode != "OFF",
            export_triangulated_mesh=True,
            check_existing=False,
            forward_axis="Y",
            up_axis="Z",
            **options,
        )

    obj_params = {
        "type": "mesh",
        "name": obj_name,
        "filename": f"meshes/{obj_name}.obj",
        "material": "default",
    }

    ctx.already_exported[obj_id] = obj_params

    return obj_params


def write_meshes(ctx, meshes, obj_name, apply_transform=True):

    # first, save the selection, then select the single mesh we want to export
    viewport_selection = ctx.context.selected_objects
    bpy.ops.object.select_all(action="DESELECT")

    for mesh in meshes:
        mesh.select_set(True)

    obj_json = write_obj(ctx, obj_name, apply_transform)

    # Now restore the previous selection
    bpy.ops.object.select_all(action="DESELECT")
    for ob in viewport_selection:
        ob.select_set(True)

    return obj_json

def export(ctx, meshable_objects):
    if not os.path.exists(ctx.directory + "/meshes"):
        os.makedirs(ctx.directory + "/meshes")

    surfaces_json = []
    
    # Only process mesh objects if they exist
    if meshable_objects:
        if ctx.mesh_mode == "SINGLE":
            ctx.info("Exporting a single scene-wide OBJ file.")
            obj_name, _ = os.path.splitext(ctx.filepath)
            obj_name = os.path.basename(obj_name)
            surfaces_json.append(write_meshes(ctx, meshable_objects, obj_name))
        else:
            ctx.info("Exporting each Blender object as a separate OBJ file.")
            for object in meshable_objects:
                to_world = object.matrix_world.copy()

                # Blender 5.0 and later can write object coordinates directly
                if bpy.app.version >= (5, 0, 0):
                    params = write_meshes(ctx, [object], object.name, apply_transform=False)
                    params["transform"] = ctx.transform_matrix(to_world)
                    surfaces_json.append(params)
                    continue

                # Before Blender 5.0, the OBJ exporter writes world coordinates, so we temporarily move the object to
                # the origin. This also changes modifiers that depend on other objects.

                # save and turn off constraints
                influences = []
                for i, c in enumerate(object.constraints):
                    influences.append(c.influence)
                    c.influence = 0.0

                object.matrix_world.identity()

                bpy.context.view_layer.update()

                params = write_meshes(ctx, [object], object.name)
                params["transform"] = ctx.transform_matrix(to_world)

                object.matrix_world = to_world
                for i, c in enumerate(object.constraints):
                    c.influence = influences[i]

                bpy.context.view_layer.update()

                surfaces_json.append(params)

    return surfaces_json
