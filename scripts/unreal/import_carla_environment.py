"""
Import FBX and OpenDRIVE assets into a CARLA Unreal Engine 4 map.

Run inside the CARLA Unreal Editor (or via UnrealEditor-Cmd), not from the
project venv:

    UnrealEditor-Cmd /path/to/CarlaUE4.uproject \\
        -ExecutePythonScript=/path/to/import_carla_environment.py \\
        -stdout -unattended -nosplash

Required environment variables:
    DIGITAL_TWIN_INPUT_FBX   Absolute path to the environment FBX mesh.
    DIGITAL_TWIN_INPUT_XODR  Absolute path to the aligned OpenDRIVE file.
    DIGITAL_TWIN_MAP_NAME    Map package name (used for content paths).

Optional:
    DIGITAL_TWIN_CARLA_MAPS_PATH  UE content root for maps
                                  (default /Game/Carla/Maps).
    DIGITAL_TWIN_ALIGNMENT_JSON   JSON manifest with ICP transform metadata.
"""

import json
import os
import sys

import unreal


def _require_env(name: str) -> str:
    """
    Read a required environment variable or exit with an error.

    Parameters
    ----------
    name : str
        Environment variable name.

    Returns
    -------
    str
        Variable value.
    """
    value = os.environ.get(name)
    if not value:
        unreal.log_error(f"Missing required environment variable: {name}")
        sys.exit(1)
    return value


def _load_alignment_transform() -> unreal.Transform:
    """
    Load an OpenDRIVE alignment transform from the optional manifest.

    Returns
    -------
    unreal.Transform
        Transform applied to imported meshes and the OpenDRIVE actor.
    """
    manifest_path = os.environ.get("DIGITAL_TWIN_ALIGNMENT_JSON")
    if not manifest_path or not os.path.isfile(manifest_path):
        return unreal.Transform()

    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    actor = manifest.get("opendrive_actor_transform", {})
    location = actor.get("location", [0.0, 0.0, 0.0])
    rotation = actor.get("rotation", [0.0, 0.0, 0.0])
    return unreal.Transform(
        unreal.Rotator(float(rotation[0]), float(rotation[1]), float(rotation[2])),
        unreal.Vector(float(location[0]), float(location[1]), float(location[2])),
        unreal.Vector(1.0, 1.0, 1.0),
    )


def import_fbx_as_static_meshes(fbx_path: str, content_path: str) -> list:
    """
    Import an FBX file into the CARLA maps content folder.

    Parameters
    ----------
    fbx_path : str
        Absolute path to the FBX file on disk.
    content_path : str
        Unreal content destination (e.g. ``/Game/Carla/Maps/workzone``).

    Returns
    -------
    list
        Imported static mesh assets.

    Raises
    ------
    RuntimeError
        If import fails or no static meshes are produced.
    """
    unreal.EditorAssetLibrary.make_directory(content_path)

    import_task = unreal.AssetImportTask()
    import_task.set_editor_property("filename", fbx_path)
    import_task.set_editor_property("destination_path", content_path)
    import_task.set_editor_property("automated", True)
    import_task.set_editor_property("save", True)
    import_task.set_editor_property("replace_existing", True)

    options = unreal.FbxImportUI()
    options.set_editor_property("import_mesh", True)
    options.set_editor_property("import_as_skeletal", False)
    options.set_editor_property("automated_import_should_detect_type", False)
    options.set_editor_property("mesh_type_to_import", unreal.FBXImportType.FBXIT_STATIC_MESH)
    options.set_editor_property("normal_import_method", unreal.FBXNormalImportType.FBXNIM_IMPORT_NORMALS)
    options.set_editor_property("auto_generate_collision", False)
    import_task.set_editor_property("options", options)

    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    asset_tools.import_asset_tasks([import_task])

    static_meshes = [
        obj for obj in import_task.get_objects() if isinstance(obj, unreal.StaticMesh)
    ]
    if not static_meshes:
        raise RuntimeError(f"FBX import did not produce static meshes: {fbx_path}")

    for mesh in static_meshes:
        unreal.log(f"Imported static mesh: {mesh.get_path_name()}")

    return static_meshes


def place_static_meshes(static_meshes: list, alignment: unreal.Transform) -> None:
    """
    Place imported static meshes in the active level.

    Parameters
    ----------
    static_meshes : list
        Static mesh assets to spawn.
    alignment : unreal.Transform
        World transform applied to each placed mesh.

    Returns
    -------
    None
    """
    for mesh in static_meshes:
        actor = unreal.EditorLevelLibrary.spawn_actor_from_object(
            mesh,
            alignment.translation,
            alignment.rotation,
        )
        if actor is None:
            raise RuntimeError(f"Failed to place static mesh: {mesh.get_path_name()}")
        unreal.log(f"Placed mesh actor: {actor.get_name()}")


def copy_opendrive_to_carla_content(xodr_path: str, map_name: str) -> str:
    """
    Copy an OpenDRIVE file into CARLA's OpenDrive content folder.

    CARLA expects ``Content/Carla/Maps/OpenDrive/{map_name}.xodr`` so the
    OpenDrive actor can load driving logic, spawn points, and route planners.

    Parameters
    ----------
    xodr_path : str
        Source aligned ``.xodr`` file.
    map_name : str
        Destination map basename.

    Returns
    -------
    str
        Absolute destination path inside the CARLA project.
    """
    project_dir = unreal.Paths.project_content_dir()
    destination_dir = os.path.join(project_dir, "Carla", "Maps", "OpenDrive")
    os.makedirs(destination_dir, exist_ok=True)

    destination_path = os.path.join(destination_dir, f"{map_name}.xodr")
    unreal.EditorAssetLibrary.copy_file(xodr_path, destination_path)
    unreal.log(f"Copied OpenDRIVE map to: {destination_path}")
    return destination_path


def spawn_opendrive_actor(map_name: str, alignment: unreal.Transform) -> None:
    """
    Spawn CARLA's OpenDrive actor to generate routes and spawn points.

    Parameters
    ----------
    map_name : str
        Map basename matching the copied ``.xodr`` file.
    alignment : unreal.Transform
        Actor transform matching the aligned mesh placement.

    Returns
    -------
    None
    """
    actor_class = unreal.load_class(None, "/Script/Carla.OpenDriveActor")
    if actor_class is None:
        unreal.log_warning(
            "OpenDriveActor class not found. Copy the .xodr file manually and "
            "drag an OpenDrive actor into the level in the editor."
        )
        return

    actor = unreal.EditorLevelLibrary.spawn_actor_from_class(
        actor_class,
        alignment.translation,
        alignment.rotation,
    )
    if actor is None:
        unreal.log_warning("Failed to spawn OpenDriveActor.")
        return

    actor.set_actor_label(f"OpenDrive_{map_name}")
    unreal.log(f"Spawned OpenDrive actor for map: {map_name}")


def main() -> None:
    """Import FBX, copy OpenDRIVE, and set up CARLA driving logic."""
    fbx_path = _require_env("DIGITAL_TWIN_INPUT_FBX")
    xodr_path = _require_env("DIGITAL_TWIN_INPUT_XODR")
    map_name = _require_env("DIGITAL_TWIN_MAP_NAME")
    maps_root = os.environ.get("DIGITAL_TWIN_CARLA_MAPS_PATH", "/Game/Carla/Maps")
    content_path = f"{maps_root}/{map_name}"

    if not os.path.isfile(fbx_path):
        unreal.log_error(f"Input FBX not found: {fbx_path}")
        sys.exit(1)
    if not os.path.isfile(xodr_path):
        unreal.log_error(f"Input XODR not found: {xodr_path}")
        sys.exit(1)

    alignment = _load_alignment_transform()
    static_meshes = import_fbx_as_static_meshes(fbx_path, content_path)
    place_static_meshes(static_meshes, alignment)
    copy_opendrive_to_carla_content(xodr_path, map_name)
    spawn_opendrive_actor(map_name, alignment)
    unreal.log(f"CARLA environment import complete for map: {map_name}")


if __name__ == "__main__":
    main()
