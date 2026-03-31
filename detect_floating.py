#!/usr/bin/env python3
"""
Detect truly floating/unsupported geometry (not just overhangs).
"""

import numpy as np
import trimesh
from pathlib import Path

def find_floating_faces(mesh, layer_height=0.2):
    """
    Find faces that have no support structure below them.
    
    A face is "floating" if when you print layer by layer from Z=0 upward,
    this face's cross-section at its Z level has no adjacent geometry in
    the layer below to support it.
    """
    
    faces = mesh.faces
    vertices = mesh.vertices
    face_normals = mesh.face_normals
    
    floating_faces = []
    
    print("Analyzing each face for support...")
    
    for face_idx, face in enumerate(faces):
        # Get face vertices and center
        face_verts = vertices[face]
        face_center = face_verts.mean(axis=0)
        face_z = face_center[2]
        
        # Skip faces that are at or below the build plate
        if face_z < layer_height:
            continue
        
        # Get the normal
        normal = face_normals[face_idx]
        
        # Check if this face points downward (negative Z component)
        # A downward-pointing face needs support below
        if normal[2] < -0.1:  # Face pointing downward
            # Cast a ray straight down from face center
            ray_start = face_center.copy()
            ray_start[2] = face_z + 0.1
            ray_dir = np.array([0, 0, -1])
            
            # Check intersection
            hit_loc, _, _ = mesh.ray.intersects_location([ray_start], [ray_dir], multiple_hits=True)
            
            # Find support: geometry directly below within the same XY footprint
            support_found = False
            if len(hit_loc) > 1:  # More than one intersection (the face itself)
                for hit in hit_loc[1:]:  # Skip first hit (the face itself)
                    if hit[2] < face_z - layer_height:  # Geometry below
                        support_found = True
                        break
            
            if not support_found:
                floating_faces.append((face_idx, face_center, face_z))
    
    return floating_faces

# Alternative: Use layer-by-layer analysis
def analyze_layer_support(mesh, z_levels=None, step=0.5):
    """
    Analyze support for each printed layer.
    """
    if z_levels is None:
        z_min = mesh.bounds[0][2]
        z_max = mesh.bounds[1][2]
        z_levels = np.arange(z_min, z_max, step)
    
    print(f"\nLayer-by-layer analysis (step={step}mm):")
    print()
    
    problematic_layers = []
    
    for z in z_levels:
        # Get 2D cross-section at this Z
        cross_section = mesh.section(plane_origin=[0,0,z], plane_normal=[0,0,1])
        
        if cross_section is None:
            continue
        
        # For each Z, check if there's support below
        if z > mesh.bounds[0][2] + step:
            z_below = z - step
            cross_section_below = mesh.section(plane_origin=[0,0,z_below], plane_normal=[0,0,1])
            
            if cross_section_below is None and len(cross_section.entities) > 0:
                # There's geometry at z but nothing at z-step
                problematic_layers.append(z)
    
    if problematic_layers:
        print(f"⚠️  Potential floating layers detected:")
        for z in problematic_layers[:10]:  # Show first 10
            print(f"   Z = {z:.2f}mm: Geometry exists but may lack support below")
    else:
        print("✅ No obvious floating layers detected")
    
    return problematic_layers

def main():
    mesh_path = Path("ztz99a_tank.stl")
    
    if not mesh_path.exists():
        print(f"Error: {mesh_path} not found")
        return
    
    print("Loading mesh...")
    mesh = trimesh.load(mesh_path)
    
    print("=" * 60)
    print("DETAILED FLOATING GEOMETRY DETECTION")
    print("=" * 60)
    print()
    
    # Check layer support
    problematic = analyze_layer_support(mesh, step=0.2)
    
    print()
    print("=" * 60)
    print("SUMMARY:")
    if problematic:
        print(f"Found {len(problematic)} potentially problematic layers")
        print("\n💡 SOLUTION: Use Bambu Studio with:")
        print("   • Arachne wall generator (better float detection)")
        print("   • Thin wall detection enabled")
        print("   • Tree supports for these specific areas")
    else:
        print("No critical floating geometry issues detected!")
    print("=" * 60)

if __name__ == "__main__":
    main()
