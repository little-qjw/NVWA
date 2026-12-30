import os
import sys
import json
import struct
import base64
from pathlib import Path
from io import BytesIO

try:
    import trimesh
    import numpy as np
    import pygltflib
    from PIL import Image
except ImportError:
    print("Required libraries not found. Installing...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "trimesh[easy]", "numpy", "pygltflib", "Pillow"])
    import trimesh
    import numpy as np
    import pygltflib
    from PIL import Image


def extract_texture_from_gltf(gltf, material_index=0):
    """
    Extract texture image from glTF material.
    
    Args:
        gltf: pygltflib.GLTF2 object
        material_index: Index of the material
    
    Returns:
        PIL Image object or None
    """
    try:
        if material_index >= len(gltf.materials):
            return None
        
        material = gltf.materials[material_index]
        
        # Check for base color texture
        if material.pbrMetallicRoughness is None:
            print(f"  No PBR material found")
            return None
        
        if material.pbrMetallicRoughness.baseColorTexture is None:
            print(f"  No base color texture in material")
            return None
        
        texture_index = material.pbrMetallicRoughness.baseColorTexture.index
        texture = gltf.textures[texture_index]
        
        # Get the image
        if texture.source is None:
            print(f"  Texture has no source image")
            return None
        
        image_index = texture.source
        image_data = gltf.images[image_index]
        
        # Handle different image storage methods
        if image_data.uri:
            # Check if it's a data URI (base64 encoded)
            if image_data.uri.startswith('data:'):
                # Extract base64 data
                header, encoded = image_data.uri.split(',', 1)
                image_bytes = base64.b64decode(encoded)
                img = Image.open(BytesIO(image_bytes))
                print(f"  Found texture from data URI: {img.size}, mode: {img.mode}")
                return img
            else:
                print(f"  External texture URI not supported: {image_data.uri}")
                return None
        
        elif image_data.bufferView is not None:
            # Image is stored in a buffer view
            buffer_view_index = image_data.bufferView
            buffer_view = gltf.bufferViews[buffer_view_index]
            
            # Get the binary data
            binary_blob = gltf.binary_blob()
            if binary_blob is None:
                print(f"  No binary blob found")
                return None
            
            image_bytes = binary_blob[buffer_view.byteOffset:
                                     buffer_view.byteOffset + buffer_view.byteLength]
            
            img = Image.open(BytesIO(image_bytes))
            print(f"  Found texture from buffer: {img.size}, mode: {img.mode}")
            return img
        
        else:
            print(f"  Image has no URI or bufferView")
            return None
            
    except Exception as e:
        print(f"  Error extracting texture: {str(e)}")
        import traceback
        traceback.print_exc()
    
    return None


def sample_texture_to_vertex_colors(mesh, texture_image):
    """
    Sample texture at UV coordinates to create vertex colors.
    
    Args:
        mesh: Trimesh object
        texture_image: PIL Image object
    
    Returns:
        numpy array of vertex colors (N, 3) in range [0, 1]
    """
    try:
        if not hasattr(mesh.visual, 'uv') or mesh.visual.uv is None:
            print(f"  No UV coordinates found - cannot sample texture")
            return None
        
        uv = mesh.visual.uv
        
        if len(uv) != len(mesh.vertices):
            print(f"  Warning: UV count ({len(uv)}) != Vertex count ({len(mesh.vertices)})")
            # Try to match UVs to vertices through faces
            # This is a more complex case - for now, return None
            return None
        
        # Convert texture to numpy array
        texture_array = np.array(texture_image.convert('RGB'))
        height, width = texture_array.shape[:2]
        
        print(f"  Sampling texture ({width}x{height}) at {len(uv)} UV coordinates...")
        
        # Sample texture at each UV coordinate
        vertex_colors = np.zeros((len(uv), 3), dtype=np.float32)
        
        for i, (u, v) in enumerate(uv):
            # Convert UV (0-1) to pixel coordinates
            # V is flipped in texture coordinates (0 at top in images, 0 at bottom in UV)
            x = int(u * (width - 1))
            y = int((1.0 - v) * (height - 1))
            
            # Clamp to image bounds
            x = max(0, min(x, width - 1))
            y = max(0, min(y, height - 1))
            
            # Get color from texture
            vertex_colors[i] = texture_array[y, x] / 255.0
        
        print(f"  Successfully sampled texture to vertex colors")
        return vertex_colors
        
    except Exception as e:
        print(f"  Error sampling texture: {str(e)}")
        import traceback
        traceback.print_exc()
    
    return None


def extract_vertex_colors_from_gltf(gltf, mesh_index=0):
    """
    Extract vertex colors directly from glTF COLOR_0 attribute.
    
    Args:
        gltf: pygltflib.GLTF2 object
        mesh_index: Index of the mesh to extract colors from
    
    Returns:
        numpy array of vertex colors or None
    """
    try:
        if mesh_index >= len(gltf.meshes):
            return None
        
        mesh = gltf.meshes[mesh_index]
        all_colors = []
        
        # Iterate through all primitives in the mesh
        for primitive in mesh.primitives:
            # Check if COLOR_0 attribute exists
            if not hasattr(primitive.attributes, 'COLOR_0') or primitive.attributes.COLOR_0 is None:
                print(f"  No COLOR_0 attribute in primitive")
                continue
            
            color_accessor_index = primitive.attributes.COLOR_0
            color_accessor = gltf.accessors[color_accessor_index]
            
            # Check if bufferView is None
            if color_accessor.bufferView is None:
                print(f"  COLOR_0 accessor has no bufferView (sparse or invalid)")
                continue
            
            color_buffer_view = gltf.bufferViews[color_accessor.bufferView]
            
            # Get the binary data
            binary_blob = gltf.binary_blob()
            if binary_blob is None:
                print(f"  No binary blob found")
                continue
            
            color_data = binary_blob[color_buffer_view.byteOffset:
                                    color_buffer_view.byteOffset + color_buffer_view.byteLength]
            
            # Determine the component type and count
            component_type = color_accessor.componentType
            count = color_accessor.count
            
            # ComponentType: 5121=UNSIGNED_BYTE, 5123=UNSIGNED_SHORT, 5126=FLOAT
            if component_type == 5121:  # UNSIGNED_BYTE
                dtype = np.uint8
            elif component_type == 5123:  # UNSIGNED_SHORT
                dtype = np.uint16
            elif component_type == 5126:  # FLOAT
                dtype = np.float32
            else:
                print(f"  Unknown component type: {component_type}")
                continue
            
            # Determine number of components (RGB=3, RGBA=4)
            accessor_type = color_accessor.type
            if accessor_type == "VEC3":
                num_components = 3
            elif accessor_type == "VEC4":
                num_components = 4
            else:
                print(f"  Unknown accessor type: {accessor_type}")
                continue
            
            # Parse the color data
            colors = np.frombuffer(color_data, dtype=dtype).reshape((count, num_components))
            
            # Normalize to 0-1 range if needed
            if dtype == np.uint8:
                colors = colors.astype(np.float32) / 255.0
            elif dtype == np.uint16:
                colors = colors.astype(np.float32) / 65535.0
            
            # If RGBA, keep only RGB
            if num_components == 4:
                colors = colors[:, :3]
            
            all_colors.append(colors)
            print(f"  Found {count} vertex colors in COLOR_0 (type: {dtype.__name__}, components: {num_components})")
        
        if all_colors:
            return np.vstack(all_colors)
        
    except Exception as e:
        print(f"  Error extracting vertex colors from COLOR_0: {str(e)}")
        import traceback
        traceback.print_exc()
    
    return None


def get_vertex_colors_comprehensive(glb_path, mesh):
    """
    Try multiple methods to extract vertex colors from a GLB file.
    
    Args:
        glb_path: Path to GLB file
        mesh: Trimesh object
    
    Returns:
        numpy array of vertex colors or None
    """
    colors = None
    
    # Method 1: Check trimesh's built-in vertex colors
    print(f"  Method 1: Checking trimesh vertex colors...")
    if hasattr(mesh.visual, 'vertex_colors') and mesh.visual.vertex_colors is not None:
        vertex_colors = mesh.visual.vertex_colors
        # Check if they're not all white
        if not np.allclose(vertex_colors[:, :3], 255):
            colors = vertex_colors
            print(f"  ✓ Found vertex colors via trimesh ({len(colors)} vertices)")
            return colors
        else:
            print(f"  All vertex colors are white - trying other methods...")
    
    # Method 2: Load GLB and try to extract from COLOR_0
    try:
        print(f"  Method 2: Reading COLOR_0 attribute from glTF...")
        gltf = pygltflib.GLTF2().load(glb_path)
        
        # Try to extract from all meshes
        for mesh_idx in range(len(gltf.meshes)):
            colors = extract_vertex_colors_from_gltf(gltf, mesh_idx)
            if colors is not None:
                return colors
        
    except Exception as e:
        print(f"  Method 2 failed: {str(e)}")
    
    # Method 3: Extract texture and sample it
    try:
        print(f"  Method 3: Extracting and sampling texture...")
        gltf = pygltflib.GLTF2().load(glb_path)
        
        # Try to find texture in materials
        for mat_idx in range(len(gltf.materials)):
            texture_image = extract_texture_from_gltf(gltf, mat_idx)
            if texture_image is not None:
                colors = sample_texture_to_vertex_colors(mesh, texture_image)
                if colors is not None:
                    print(f"  ✓ Created vertex colors from texture")
                    return colors
        
    except Exception as e:
        print(f"  Method 3 failed: {str(e)}")
        import traceback
        traceback.print_exc()
    
    # Method 4: Check material base color
    try:
        print(f"  Method 4: Checking material base color...")
        if hasattr(mesh.visual, 'material') and mesh.visual.material is not None:
            material = mesh.visual.material
            if hasattr(material, 'baseColorFactor'):
                base_color = np.array(material.baseColorFactor[:3])
                # Check if it's not just white
                if not np.allclose(base_color, [1.0, 1.0, 1.0]) and not np.allclose(base_color, [255, 255, 255]):
                    print(f"  Found base color in material: {base_color}")
                    # Normalize if needed
                    if base_color.max() > 1.5:
                        base_color = base_color / 255.0
                    # Create uniform color for all vertices
                    colors = np.tile(base_color, (len(mesh.vertices), 1))
                    return colors
    except Exception as e:
        print(f"  Method 4 failed: {str(e)}")
    
    print(f"  ✗ No vertex colors found using any method")
    return None


def convert_glb_to_obj_with_colors(glb_path, obj_path):
    """
    Convert a GLB file to OBJ format while preserving vertex colors.
    
    Args:
        glb_path: Path to input GLB file
        obj_path: Path to output OBJ file
    """
    try:
        # Load the GLB file
        print(f"Loading {glb_path}...")
        # Keep semantic vertex indices identical for fitting and rigging.
        scene = trimesh.load(glb_path, force='scene', process=not str(glb_path).lower().endswith('_uv.glb'))
        
        # Get all meshes from the scene
        meshes = []
        if isinstance(scene, trimesh.Scene):
            for name, geometry in scene.geometry.items():
                if isinstance(geometry, trimesh.Trimesh):
                    meshes.append(geometry)
        else:
            meshes = [scene]
        
        if not meshes:
            print(f"No meshes found in {glb_path}")
            return False
        
        # Combine all meshes
        if len(meshes) > 1:
            combined_mesh = trimesh.util.concatenate(meshes)
        else:
            combined_mesh = meshes[0]
        
        # Try comprehensive vertex color extraction
        print(f"Attempting to extract vertex colors...")
        vertex_colors = get_vertex_colors_comprehensive(glb_path, combined_mesh)
        
        # Verify color count matches vertex count
        if vertex_colors is not None:
            if len(vertex_colors) != len(combined_mesh.vertices):
                print(f"  Warning: Color count ({len(vertex_colors)}) != Vertex count ({len(combined_mesh.vertices)})")
                if len(vertex_colors) < len(combined_mesh.vertices):
                    print(f"  Padding colors with white...")
                    padding = np.ones((len(combined_mesh.vertices) - len(vertex_colors), 3))
                    vertex_colors = np.vstack([vertex_colors, padding])
                else:
                    print(f"  Truncating colors...")
                    vertex_colors = vertex_colors[:len(combined_mesh.vertices)]
        
        has_vertex_colors = vertex_colors is not None
        
        # Prepare output paths
        obj_file = Path(obj_path)
        mtl_file = obj_file.with_suffix('.mtl')
        
        # Write OBJ file
        print(f"Writing OBJ to {obj_path}...")
        with open(obj_file, 'w') as f:
            # Write header
            f.write("# OBJ file created from GLB\n")
            f.write(f"# Source: {glb_path}\n")
            
            if has_vertex_colors:
                f.write(f"mtllib {mtl_file.name}\n")
                f.write("usemtl vertex_colors\n")
            
            # Write vertices with colors
            vertices = combined_mesh.vertices
            if has_vertex_colors:
                # Ensure colors are in 0-1 range
                if vertex_colors.dtype == np.uint8:
                    colors = vertex_colors.astype(np.float32) / 255.0
                else:
                    colors = vertex_colors.astype(np.float32)
                
                # Clamp to 0-1 just in case
                colors = np.clip(colors, 0.0, 1.0)
                
                for v, c in zip(vertices, colors):
                    # OBJ format: v x y z r g b
                    f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f}\n")
            else:
                for v in vertices:
                    f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            
            # Write texture coordinates if they exist
            if hasattr(combined_mesh.visual, 'uv') and combined_mesh.visual.uv is not None:
                for uv in combined_mesh.visual.uv:
                    f.write(f"vt {uv[0]:.6f} {uv[1]:.6f}\n")
            
            # Write normals if they exist
            if combined_mesh.vertex_normals is not None:
                for n in combined_mesh.vertex_normals:
                    f.write(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
            
            # Write faces
            faces = combined_mesh.faces + 1  # OBJ indices start at 1
            has_uv = hasattr(combined_mesh.visual, 'uv') and combined_mesh.visual.uv is not None
            has_normals = combined_mesh.vertex_normals is not None
            
            for face in faces:
                if has_uv and has_normals:
                    f.write(f"f {face[0]}/{face[0]}/{face[0]} {face[1]}/{face[1]}/{face[1]} {face[2]}/{face[2]}/{face[2]}\n")
                elif has_normals:
                    f.write(f"f {face[0]}//{face[0]} {face[1]}//{face[1]} {face[2]}//{face[2]}\n")
                elif has_uv:
                    f.write(f"f {face[0]}/{face[0]} {face[1]}/{face[1]} {face[2]}/{face[2]}\n")
                else:
                    f.write(f"f {face[0]} {face[1]} {face[2]}\n")
        
        # Write MTL file if vertex colors exist
        if has_vertex_colors:
            print(f"Writing MTL to {mtl_file}...")
            with open(mtl_file, 'w') as f:
                f.write("# MTL file created from GLB\n")
                f.write("newmtl vertex_colors\n")
                f.write("Ka 1.000 1.000 1.000\n")
                f.write("Kd 1.000 1.000 1.000\n")
                f.write("Ks 0.000 0.000 0.000\n")
                f.write("d 1.0\n")
                f.write("illum 1\n")
        
        print(f"✓ Successfully converted {glb_path} to {obj_path}")
        if has_vertex_colors:
            print(f"✓ Vertex colors preserved ({len(vertex_colors)} vertices)")
        else:
            print(f"⚠ Warning: No vertex colors found - output will be white")
        
        return True
        
    except Exception as e:
        print(f"✗ Error converting {glb_path}: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def convert_folder(input_folder, output_folder=None):
    """
    Convert all GLB files in a folder to OBJ format.
    
    Args:
        input_folder: Path to folder containing GLB files
        output_folder: Path to output folder (optional, defaults to input_folder/obj_output)
    """
    input_path = Path(input_folder)
    
    if not input_path.exists():
        print(f"Error: Input folder '{input_folder}' does not exist")
        return False
    
    # Set output folder
    if output_folder is None:
        output_path = input_path / "obj_output"
    else:
        output_path = Path(output_folder)
    
    # Create output folder if it doesn't exist
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all GLB files
    glb_files = list(input_path.glob("*.glb")) + list(input_path.glob("*.GLB"))
    
    if not glb_files:
        print(f"No GLB files found in {input_folder}")
        return False
    
    print(f"Found {len(glb_files)} GLB file(s)")
    print(f"Output folder: {output_path}")
    print("=" * 60)
    
    # Convert each file
    success_count = 0
    for i, glb_file in enumerate(glb_files, 1):
        print(f"\n[{i}/{len(glb_files)}] Processing: {glb_file.name}")
        obj_file = output_path / f"{glb_file.stem}.obj"
        if convert_glb_to_obj_with_colors(glb_file, obj_file):
            success_count += 1
        print("-" * 60)
    
    print(f"\n{'=' * 60}")
    print(f"Conversion complete: {success_count}/{len(glb_files)} files converted successfully")
    return success_count == len(glb_files)


def convert_path(input_path, output_path=None):
    """Convert one GLB file, or retain the original folder batch behavior."""
    source = Path(input_path)
    if source.is_file():
        if source.suffix.lower() != ".glb":
            print(f"Error: Input file '{source}' is not a GLB file")
            return False

        destination = Path(output_path) if output_path else source.with_suffix(".obj")
        destination.parent.mkdir(parents=True, exist_ok=True)
        return convert_glb_to_obj_with_colors(source, destination)

    if source.is_dir():
        return convert_folder(source, output_path)

    print(f"Error: Input path '{source}' does not exist")
    return False


if __name__ == "__main__":
    if len(sys.argv) > 1:
        source_path = sys.argv[1]
        destination_path = sys.argv[2] if len(sys.argv) > 2 else None
        sys.exit(0 if convert_path(source_path, destination_path) else 1)
    else:
        print("Usage: python glb_to_obj.py <input.glb> [output.obj]")
        print("   or: python glb_to_obj.py <input_folder> [output_folder]")
        print("\nExample:")
        print("  python glb_to_obj.py ./model_uv.glb ./model_uv.obj")
        print("  python glb_to_obj.py ./my_glb_files ./my_obj_files")
        sys.exit(2)
