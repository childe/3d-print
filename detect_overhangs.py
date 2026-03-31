#!/usr/bin/env python3
"""
Overhang and floating geometry detection for 3D models.
Analyzes STL to find unsupported surfaces.
"""

import numpy as np
import trimesh
from pathlib import Path

def analyze_overhangs(mesh, angle_threshold=45.0):
    """
    Detect overhang faces in a mesh.
    
    An overhang is a face where the normal vector points more than
    angle_threshold degrees from vertical (Z-axis).
    
    Args:
        mesh: trimesh object
        angle_threshold: degrees from vertical that define overhang
    
    Returns:
        dict with overhang analysis
    """
    # Get face normals
    normals = mesh.face_normals
    
    # Vertical direction (Z-axis)
    vertical = np.array([0, 0, 1])
    
    # Calculate angle between normal and vertical
    # cos(angle) = dot(normal, vertical) / (|normal| * |vertical|)
    # Since normals are already normalized: cos(angle) = normal[2]
    angles = np.arccos(np.clip(np.abs(normals[:, 2]), 0, 1)) * 180 / np.pi
    
    # Find overhang faces
    overhang_faces = angles > angle_threshold
    overhang_indices = np.where(overhang_faces)[0]
    
    return {
        "total_faces": len(mesh.faces),
        "overhang_count": np.sum(overhang_faces),
        "overhang_percentage": 100 * np.sum(overhang_faces) / len(mesh.faces),
        "overhang_faces": overhang_indices,
        "angles": angles,
        "max_overhang_angle": np.max(angles[overhang_faces]) if np.any(overhang_faces) else 0,
    }

def find_unsupported_regions(mesh, resolution=1.0):
    """
    Find regions with no support below (floating geometry).
    
    Projects each vertex downward and checks if it hits geometry.
    """
    vertices = mesh.vertices
    
    # For each vertex, check if there's geometry below it
    unsupported = []
    
    for i, vertex in enumerate(vertices):
        # Ray starting just above the vertex, pointing down
        ray_start = vertex.copy()
        ray_start[2] -= 0.1  # Start slightly below
        ray_dir = np.array([0, 0, -1])
        
        # Check if ray hits geometry
        locations, _, _ = mesh.ray.intersects_location(
            [ray_start], [ray_dir], multiple_hits=False
        )
        
        # If no hit or hit is above the vertex, it's unsupported
        if len(locations) == 0 or locations[0][2] < vertex[2]:
            unsupported.append(i)
    
    return unsupported

def main():
    mesh_path = Path("ztz99a_tank.stl")
    
    if not mesh_path.exists():
        print(f"Error: {mesh_path} not found")
        return
    
    mesh = trimesh.load(mesh_path)
    
    print("=" * 60)
    print("3D OVERHANG AND FLOATING GEOMETRY ANALYSIS")
    print("=" * 60)
    print()
    
    # Analyze the whole mesh
    print("OVERALL MESH ANALYSIS:")
    print(f"  File: {mesh_path}")
    print(f"  Vertices: {len(mesh.vertices)}")
    print(f"  Faces: {len(mesh.faces)}")
    print()
    
    # Check for floating parts (unconnected components)
    print("CONNECTED COMPONENTS:")
    components = mesh.split(only_watertight=False)
    print(f"  Number of separate parts: {len(components)}")
    for i, comp in enumerate(components):
        print(f"    Part {i}: {len(comp.vertices)} verts, Z[{comp.bounds[0][2]:.2f}, {comp.bounds[1][2]:.2f}]")
    print()
    
    # Analyze overhangs for the combined mesh
    print("OVERHANG ANALYSIS (45° threshold):")
    overhangs = analyze_overhangs(mesh, angle_threshold=45.0)
    print(f"  Total overhang faces: {overhangs['overhang_count']} ({overhangs['overhang_percentage']:.1f}%)")
    print(f"  Max overhang angle: {overhangs['max_overhang_angle']:.1f}°")
    
    # Find extreme overhangs (>60°)
    extreme_angle = 60.0
    extreme_faces = overhangs['angles'] > extreme_angle
    if np.any(extreme_faces):
        extreme_count = np.sum(extreme_faces)
        print(f"  ⚠️  EXTREME overhangs (>{extreme_angle}°): {extreme_count} faces")
        extreme_indices = np.where(extreme_faces)[0]
        for idx in extreme_indices[:5]:  # Show first 5
            face = mesh.faces[idx]
            face_verts = mesh.vertices[face]
            face_center = face_verts.mean(axis=0)
            angle = overhangs['angles'][idx]
            print(f"      Face {idx}: angle={angle:.1f}°, center=({face_center[0]:.1f}, {face_center[1]:.1f}, {face_center[2]:.1f})")
    print()
    
    # Analyze each component
    print("PER-COMPONENT OVERHANG DETAILS:")
    for i, comp in enumerate(components):
        comp_overhangs = analyze_overhangs(comp, angle_threshold=45.0)
        print(f"  Part {i}:")
        print(f"    Overhang faces: {comp_overhangs['overhang_count']} ({comp_overhangs['overhang_percentage']:.1f}%)")
        print(f"    Max overhang angle: {comp_overhangs['max_overhang_angle']:.1f}°")
    print()
    
    print("=" * 60)
    print("RECOMMENDATIONS:")
    print("  • If overhang > 50°: Add support or redesign")
    print("  • If extreme overhangs exist: Likely source of warnings")
    print("  • Check Bambu Studio with 'Arachne' wall generator")
    print("=" * 60)

if __name__ == "__main__":
    main()
