"""Inference-only mesh postprocessing shared by live and saved-raw exports."""
from __future__ import annotations

import math
from typing import Any


def remesh_narrow_band_dc_inplace(
    mesh: Any, *, resolution: int = 1024, band: float = 1.0,
    project_back: float = 0.0,
) -> dict[str, Any]:
    """Remesh the fixed [-0.5, 0.5]³ decoder domain with narrow-band dual contouring.

    Build the BVH after hole filling and preserve the SS local-to-world transform.
    """
    import cumesh
    import torch

    if resolution <= 0 or not math.isfinite(band) or band <= 0:
        raise ValueError("remesh resolution and band must be positive")
    if not math.isfinite(project_back) or not 0 <= project_back <= 1:
        raise ValueError("remesh project_back must lie in [0, 1]")
    vertices = mesh.vertices.float().contiguous()
    faces = mesh.faces.int().contiguous()
    input_faces = len(faces)
    bvh = cumesh.cuBVH(vertices, faces)
    scale = (resolution + 3 * band) / resolution
    vertices, faces = cumesh.remeshing.remesh_narrow_band_dc(
        vertices, faces, center=torch.zeros(3, device=mesh.device),
        scale=scale, resolution=resolution, band=band,
        project_back=project_back, verbose=False, bvh=bvh,
    )
    mesh.vertices = vertices.to(mesh.device).float()
    mesh.faces = faces.to(mesh.device).int()
    del bvh
    return {
        "method": "cumesh.remeshing.remesh_narrow_band_dc",
        "resolution": resolution, "band": band, "project_back": project_back,
        "domain_scale": scale, "input_faces": input_faces,
        "output_faces": len(mesh.faces), "output_vertices": len(mesh.vertices),
    }


def postprocess_mesh(
    mesh: Any, *, target_faces: int = 1000000, fill_holes: bool = True,
    remesh: bool = True, resolution: int = 1024, band: float = 1.0,
    project_back: float = 0.0,
) -> dict[str, Any]:
    """Apply fill_holes → cuBVH/remesh → CuMesh simplify, with no fallback.

    Export raw before calling this mutating function. Requested stages that
    fail must raise, rather than silently publish an un-remeshed result.
    """
    if target_faces <= 0:
        raise ValueError("target_faces must be positive")
    report = {"order": [], "input_faces": len(mesh.faces)}
    if fill_holes:
        mesh.fill_holes(max_hole_perimeter=0.03)
        report["order"].append("fill_holes")
        report["fill_holes"] = {"max_hole_perimeter": 0.03, "output_faces": len(mesh.faces)}
    if remesh:
        report["remesh"] = remesh_narrow_band_dc_inplace(
            mesh, resolution=resolution, band=band, project_back=project_back,
        )
        report["order"].append("cumesh_remesh_narrow_band_dc")
    if remesh or len(mesh.faces) > target_faces:
        mesh.simplify(target_faces)
        report["order"].append("cumesh_simplify")
    report.update(target_faces=target_faces, output_faces=len(mesh.faces),
                  output_vertices=len(mesh.vertices))
    return report
