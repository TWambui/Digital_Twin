"""
Import an OBJ mesh and export it as FBX using the Unreal Editor Python API.

Run inside Unreal Editor (or via UnrealEditor-Cmd), not from the project venv:

    UnrealEditor-Cmd /path/to/Project.uproject \\
        -ExecutePythonScript=/path/to/import_obj_export_fbx.py \\
        -stdout -unattended -nosplash

Required environment variables:
    DIGITAL_TWIN_INPUT_OBJ   Absolute path to the source OBJ file.
    DIGITAL_TWIN_OUTPUT_FBX  Absolute path for the exported FBX file.
Optional:
    DIGITAL_TWIN_UE_CONTENT_PATH  Unreal content destination (default /Game/DigitalTwin/Meshes).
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


def import_obj_as_static_mesh(obj_path: str, content_path: str) -> unreal.StaticMesh:
    """
    Import an OBJ file into the Unreal content browser as a static mesh.

    Parameters
    ----------
    obj_path : str
        Absolute path to the OBJ file on disk.
    content_path : str
        Unreal content destination path (e.g. ``/Game/DigitalTwin/Meshes``).

    Returns
    -------
    unreal.StaticMesh
        Imported static mesh asset.

    Raises
    ------
    RuntimeError
        If import fails or no static mesh is produced.
    """
    unreal.EditorAssetLibrary.make_directory(content_path)

    import_task = unreal.AssetImportTask()
    import_task.set_editor_property("filename", obj_path)
    import_task.set_editor_property("destination_path", content_path)
    import_task.set_editor_property("automated", True)
    import_task.set_editor_property("save", True)
    import_task.set_editor_property("replace_existing", True)

    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    asset_tools.import_asset_tasks([import_task])

    imported_objects = import_task.get_objects()
    for obj in imported_objects:
        if isinstance(obj, unreal.StaticMesh):
            unreal.log(f"Imported static mesh: {obj.get_path_name()}")
            return obj

    raise RuntimeError(f"OBJ import did not produce a static mesh: {obj_path}")


def export_static_mesh_fbx(static_mesh: unreal.StaticMesh, fbx_path: str) -> None:
    """
    Export a static mesh asset to an FBX file on disk.

    Parameters
    ----------
    static_mesh : unreal.StaticMesh
        Static mesh asset to export.
    fbx_path : str
        Absolute output FBX path.

    Returns
    -------
    None
    """
    export_task = unreal.AssetExportTask()
    export_task.set_editor_property("object", static_mesh)
    export_task.set_editor_property("filename", fbx_path)
    export_task.set_editor_property("automated", True)
    export_task.set_editor_property("prompt", False)
    export_task.set_editor_property("replace_identical", True)

    options = unreal.FbxExportOption()
    export_task.set_editor_property("options", options)

    success = unreal.Exporter.run_asset_export_task(export_task)
    if not success:
        raise RuntimeError(f"FBX export failed: {fbx_path}")

    unreal.log(f"Exported FBX: {fbx_path}")


def main() -> None:
    """Import OBJ from env and export FBX for CARLA/Unreal ingestion."""
    obj_path = _require_env("DIGITAL_TWIN_INPUT_OBJ")
    fbx_path = _require_env("DIGITAL_TWIN_OUTPUT_FBX")
    content_path = os.environ.get(
        "DIGITAL_TWIN_UE_CONTENT_PATH", "/Game/DigitalTwin/Meshes"
    )

    if not os.path.isfile(obj_path):
        unreal.log_error(f"Input OBJ not found: {obj_path}")
        sys.exit(1)

    os.makedirs(os.path.dirname(fbx_path), exist_ok=True)

    static_mesh = import_obj_as_static_mesh(obj_path, content_path)
    export_static_mesh_fbx(static_mesh, fbx_path)


if __name__ == "__main__":
    main()
