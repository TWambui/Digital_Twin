"""
Import an OBJ mesh and export it as FBX using Blender's Python API.

Run headless via Blender, not from the project venv:

    blender --background --python /path/to/import_obj_export_fbx.py

Required environment variables:
    DIGITAL_TWIN_INPUT_OBJ   Absolute path to the source OBJ file.
    DIGITAL_TWIN_OUTPUT_FBX  Absolute path for the exported FBX file.
"""

import os
import sys

import bpy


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
        print(f"Missing required environment variable: {name}", file=sys.stderr)
        sys.exit(1)
    return value


def import_obj(obj_path: str) -> None:
    """
    Import an OBJ file into the active Blender scene.

    Parameters
    ----------
    obj_path : str
        Absolute path to the OBJ file on disk.

    Returns
    -------
    None
    """
    if hasattr(bpy.ops.wm, "obj_import"):
        bpy.ops.wm.obj_import(filepath=obj_path)
        return

    bpy.ops.import_scene.obj(filepath=obj_path)


def export_fbx(fbx_path: str) -> None:
    """
    Export the active Blender scene to an FBX file.

    Parameters
    ----------
    fbx_path : str
        Absolute output FBX path.

    Returns
    -------
    None
    """
    bpy.ops.export_scene.fbx(filepath=fbx_path)


def main() -> None:
    """Import OBJ from env and export FBX for CARLA/Unreal ingestion."""
    obj_path = _require_env("DIGITAL_TWIN_INPUT_OBJ")
    fbx_path = _require_env("DIGITAL_TWIN_OUTPUT_FBX")

    if not os.path.isfile(obj_path):
        print(f"Input OBJ not found: {obj_path}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(fbx_path), exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    import_obj(obj_path)
    export_fbx(fbx_path)
    print(f"Exported FBX: {fbx_path}")


if __name__ == "__main__":
    main()
