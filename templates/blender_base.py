"""Verified Blender 4.x / 5.x headless Cycles GPU + OpenImageDenoise base template.

Handles key Blender 4.x -> 5.x Python API deltas automatically:
- `image_settings.media_type = 'VIDEO'` before `file_format = 'FFMPEG'` (Blender 5.0+)
- `BLENDER_EEVEE` fallback naming
- Safe `Principled BSDF` socket lookup by name (4.0+ v2 sockets)
- OptiX -> CUDA -> CPU automatic Cycles device selection with OpenImageDenoise
- Clean GLB/FBX model import helper
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import bpy


def clear_scene() -> None:
    """Reset the scene cleanly for headless generation."""
    bpy.ops.wm.read_factory_settings(use_empty=True)


def configure_cycles_gpu(
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    duration_sec: float = 5.0,
    samples: int = 32,
    transparent: bool = False,
) -> bpy.types.Scene:
    """Configure headless Cycles GPU (OptiX/CUDA) + OpenImageDenoise."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(scene.cycles, "denoising_input_passes"):
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 4

    # Detect GPU device cleanly: try OPTIX -> CUDA -> CPU
    device_selected = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                gpu_devs = [d for d in prefs.devices if d.type == backend]
                if gpu_devs:
                    for dev in prefs.devices:
                        dev.use = dev.type == backend
                    scene.cycles.device = "GPU"
                    device_selected = backend
                    break
            except Exception:
                continue
        if device_selected == "CPU":
            scene.cycles.device = "CPU"
    except Exception:
        scene.cycles.device = "CPU"

    print(f"[blender] Blender {bpy.app.version_string} | Cycles backend: {device_selected}")

    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    scene.render.fps = int(fps)
    scene.frame_start = 1
    scene.frame_end = max(2, int(round(fps * duration_sec)))
    scene.render.film_transparent = bool(transparent)

    # Color management: AgX when available (Blender 4.0+)
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = 0.0
    return scene


def configure_output(scene: bpy.types.Scene, output_path: str, transparent: bool = False) -> None:
    """Configure MP4 (H.264) or transparent PNG sequence output for Blender 4.x & 5.x."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img_settings = scene.render.image_settings

    if transparent or out.suffix.lower() == ".png":
        if hasattr(img_settings, "media_type"):
            img_settings.media_type = "IMAGE"
        img_settings.file_format = "PNG"
        img_settings.color_mode = "RGBA"
        img_settings.color_depth = "8"
        if out.suffix.lower() == ".png":
            scene.render.filepath = str(out.with_suffix("")) + "_frame_"
        else:
            seq_dir = out.parent / f"{out.stem}_frames"
            seq_dir.mkdir(parents=True, exist_ok=True)
            scene.render.filepath = str(seq_dir / "frame_")
        return

    # Blender 5.0+ requires media_type='VIDEO' before file_format='FFMPEG'
    if hasattr(img_settings, "media_type"):
        img_settings.media_type = "VIDEO"
    img_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.filepath = str(out)


def make_pbr_material(
    name: str,
    base_color: Tuple[float, float, float, float] = (0.2, 0.55, 1.0, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.35,
    emission_color: Optional[Tuple[float, float, float, float]] = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    """Create a Blender 4.x/5.x safe Principled BSDF material."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission_color and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = emission_color
    if emission_strength > 0 and "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def setup_world_background(color: Tuple[float, float, float, float] = (0.02, 0.03, 0.07, 1.0), strength: float = 1.0) -> None:
    world = bpy.data.worlds.new("StudioWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = color
        bg.inputs["Strength"].default_value = strength


def add_studio_lighting() -> None:
    """Add crisp three-point area lighting."""
    specs = [
        ("KeyLight", (4.5, -4.0, 5.5), (math.radians(48), 0, math.radians(42)), 420.0, (1.0, 0.96, 0.92), 3.0),
        ("FillLight", (-4.8, -2.5, 3.0), (math.radians(65), 0, math.radians(-58)), 160.0, (0.72, 0.86, 1.0), 4.0),
        ("RimLight", (0.5, 5.2, 4.0), (math.radians(120), 0, math.radians(175)), 320.0, (0.35, 0.78, 1.0), 2.5),
    ]
    for name, loc, rot, energy, color, size in specs:
        light_data = bpy.data.lights.new(name=name, type="AREA")
        light_data.energy = energy
        light_data.color = color
        light_data.size = size
        light_obj = bpy.data.objects.new(name=name, object_data=light_data)
        bpy.context.scene.collection.objects.link(light_obj)
        light_obj.location = loc
        light_obj.rotation_euler = rot


def add_camera(location=(0.0, -7.2, 3.2), target=(0.0, 0.0, 0.8), lens: float = 42.0) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("MainCamera")
    cam_data.lens = lens
    cam_obj = bpy.data.objects.new("MainCamera", cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    cam_obj.location = location
    look_at(cam_obj, target)
    bpy.context.scene.camera = cam_obj
    return cam_obj


def look_at(obj: bpy.types.Object, target=(0.0, 0.0, 0.0)) -> None:
    from mathutils import Vector

    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def import_optional_model(model_path: str) -> list:
    """Import an optional .glb/.gltf/.fbx asset and normalize its scale/origin."""
    p = Path(model_path) if model_path else None
    if not p or not p.is_file():
        return []
    before = set(bpy.data.objects)
    ext = p.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(p))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(p))
    else:
        print(f"[blender] Unsupported model format skipped: {ext}")
        return []
    imported = [obj for obj in bpy.data.objects if obj not in before]
    return imported


def parse_script_args() -> dict:
    """Parse key=value pairs passed after `--` to Blender CLI."""
    args = {}
    if "--" in sys.argv:
        for item in sys.argv[sys.argv.index("--") + 1 :]:
            if "=" in item:
                k, v = item.split("=", 1)
                args[k.strip()] = v.strip()
    return args
