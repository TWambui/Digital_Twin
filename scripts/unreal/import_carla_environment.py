"""
Import FBX and OpenDRIVE assets into a CARLA Unreal Engine 4 map.

Run inside the CARLA Unreal Editor (or via UnrealEditor-Cmd), not from the
project venv:

    UnrealEditor-Cmd /path/to/CarlaUE4.uproject \\
        -ExecutePythonScript=/path/to/import_carla_environment.py \\
        -stdout -unattended -nosplash

Required environment variables:
    DIGITAL_TWIN_INPUT_FBX   Absolute path to the environment FBX mesh.
    DIGITAL_TWIN_INPUT_XODR  Absolute path to the OpenDRIVE file.
    DIGITAL_TWIN_MAP_NAME    Map package name (used for content paths).

Optional:
    DIGITAL_TWIN_CARLA_MAPS_PATH  UE content root for maps
                                  (default /Game/Carla/Maps).

The mesh and the OpenDRIVE map are derived from the same point cloud and
already share a coordinate frame, so both are placed at the world origin.
"""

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


def place_static_meshes(static_meshes: list) -> None:
    """
    Place imported static meshes at the world origin of the active level.

    The FBX already carries the scan's coordinates, so no placement transform
    is applied.

    Parameters
    ----------
    static_meshes : list
        Static mesh assets to spawn.

    Returns
    -------
    None
    """
    for mesh in static_meshes:
        actor = unreal.EditorLevelLibrary.spawn_actor_from_object(
            mesh,
            unreal.Vector(0.0, 0.0, 0.0),
            unreal.Rotator(0.0, 0.0, 0.0),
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
        Source ``.xodr`` file.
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


def spawn_opendrive_actor(map_name: str) -> None:
    """
    Spawn CARLA's OpenDrive actor to generate routes and spawn points.

    The actor is placed at the world origin: the ``.xodr`` shares its frame
    with the mesh, so no offset is applied.

    Parameters
    ----------
    map_name : str
        Map basename matching the copied ``.xodr`` file.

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
        unreal.Vector(0.0, 0.0, 0.0),
        unreal.Rotator(0.0, 0.0, 0.0),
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

    static_meshes = import_fbx_as_static_meshes(fbx_path, content_path)
    place_static_meshes(static_meshes)
    copy_opendrive_to_carla_content(xodr_path, map_name)
    spawn_opendrive_actor(map_name)
    unreal.log(f"CARLA environment import complete for map: {map_name}")


if __name__ == "__main__":
    main()
