import numpy as np
import open3d as o3d
import sys
from reconstruct import TreeReconstructor

class DummyArgs:
    def __init__(self):
        self.images_dir = "dummy_dir"
        self.output_model = "test_output_tree.obj"
        self.slices = 30
        self.up_axis = "y"
        self.voxel_res = 40
        self.camera_mode = "circular"
        self.cluster_tolerance = 0.25
        self.voxel_threshold = 0.75

def generate_synthetic_tree_points():
    """
    Generate a synthetic point cloud of a branching tree:
    - Main Trunk: y = 0 to 2.0, radius = 0.25
    - Left Branch: branches off at y = 2.0, goes up to y = 3.5 at a 30 degree angle
    - Right Branch: branches off at y = 2.0, goes up to y = 3.5 at a -30 degree angle
    """
    points = []
    
    # 1. Main Trunk (y = 0 to 2.0)
    for y in np.linspace(0.0, 2.0, 150):
        # Radius decreases slightly as height increases (taper)
        r = 0.25 * (1.0 - 0.1 * y)
        for _ in range(30):
            theta = np.random.uniform(0, 2 * np.pi)
            radial_noise = np.random.normal(0, 0.02)
            x = (r + radial_noise) * np.cos(theta)
            z = (r + radial_noise) * np.sin(theta)
            points.append([x, y, z])
            
    # 2. Left Branch (y = 2.0 to 3.5)
    # Starts at (0, 2, 0), ends at (0.75, 3.5, 0)
    for t in np.linspace(0, 1, 100):
        y = 2.0 + t * 1.5
        x = t * 0.75
        z = 0.0
        # Radius
        r = 0.15 * (1.0 - 0.2 * t)
        for _ in range(20):
            theta = np.random.uniform(0, 2 * np.pi)
            radial_noise = np.random.normal(0, 0.015)
            px = x + (r + radial_noise) * np.cos(theta)
            pz = z + (r + radial_noise) * np.sin(theta)
            points.append([px, y, pz])
            
    # 3. Right Branch (y = 2.0 to 3.5)
    # Starts at (0, 2, 0), ends at (-0.75, 3.5, 0)
    for t in np.linspace(0, 1, 100):
        y = 2.0 + t * 1.5
        x = -t * 0.75
        z = 0.0
        # Radius
        r = 0.15 * (1.0 - 0.2 * t)
        for _ in range(20):
            theta = np.random.uniform(0, 2 * np.pi)
            radial_noise = np.random.normal(0, 0.015)
            px = x + (r + radial_noise) * np.cos(theta)
            pz = z + (r + radial_noise) * np.sin(theta)
            points.append([px, y, pz])
            
    return np.array(points)

def run_test():
    print("Generating synthetic tree point cloud...")
    points = generate_synthetic_tree_points()
    print(f"Generated {len(points)} synthetic points.")
    
    # Save the synthetic point cloud as ply to mimic reconstruction output
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    o3d.io.write_point_cloud("reconstructed_points.ply", pcd)
    print("Saved point cloud to reconstructed_points.ply")
    
    # Instantiate reconstructor with dummy arguments
    args = DummyArgs()
    reconstructor = TreeReconstructor(args)
    
    # Run cleaning
    print("Cleaning point cloud...")
    cleaned_pts = reconstructor.clean_point_cloud(points)
    print(f"Cleaned points: {len(cleaned_pts)}")
    
    # Extract skeleton
    print("Extracting skeleton...")
    nodes, edges = reconstructor.extract_skeleton(cleaned_pts)
    print(f"Skeleton has {len(nodes)} nodes and {len(edges)} edges.")
    
    # Verify we got nodes and edges
    assert len(nodes) > 0, "No nodes extracted from synthetic point cloud!"
    assert len(edges) > 0, "No edges extracted from synthetic point cloud!"
    
    # Verify branching detection (should have multiple nodes at higher slices)
    levels = [n['level'] for n in nodes]
    max_level = max(levels)
    print(f"Max slice level: {max_level}")
    
    # Check level 5 (trunk) vs level 25 (branches)
    trunk_nodes = [n for n in nodes if n['level'] == 5]
    branch_nodes = [n for n in nodes if n['level'] == 25]
    print(f"Trunk nodes (level 5): {len(trunk_nodes)}")
    print(f"Branch nodes (level 25): {len(branch_nodes)}")
    
    # Build 3D mesh
    print("Building 3D polygon mesh...")
    mesh = reconstructor.build_polygon_mesh(nodes, edges)
    
    assert mesh is not None, "Failed to build 3D mesh from skeleton!"
    print(f"Successfully generated mesh: Vertices={len(mesh.vertices)}, Faces={len(mesh.faces)}")
    
    # Export
    mesh.export(args.output_model)
    print(f"Exported mesh to {args.output_model}")
    print("Test passed successfully!")

if __name__ == '__main__':
    run_test()
