import os
import sys
import argparse
import glob
import cv2
import numpy as np
import trimesh
import open3d as o3d
from scipy.spatial import distance

class TreeReconstructor:
    def __init__(self, args):
        self.args = args
        self.images_dir = args.images_dir
        self.output_model = args.output_model
        self.slices = args.slices
        self.up_axis = args.up_axis.lower()
        self.voxel_resolution = args.voxel_res
        self.camera_mode = args.camera_mode
        self.cluster_tolerance = args.cluster_tolerance
        self.voxel_threshold = args.voxel_threshold

    def load_images(self):
        extensions = ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']
        image_files = []
        for ext in extensions:
            image_files.extend(glob.glob(os.path.join(self.images_dir, ext)))
        image_files = sorted(image_files)
        
        images = []
        for path in image_files:
            img = cv2.imread(path)
            if img is not None:
                images.append((os.path.basename(path), img))
        
        print(f"Loaded {len(images)} images from {self.images_dir}")
        return images

    def extract_silhouette(self, img):
        """
        Segment the tree from the background. 
        Assumes sky is generally bright/blue and the tree is darker or colored (green/brown).
        """
        # Convert to HSV color space
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        
        # Segment out bright white/grey sky and blue sky
        # Sky is typically bright (v > 150) and low saturation (s < 60)
        # Or blue sky (h between 90 and 130) with medium/high brightness
        is_sky = ((v > 150) & (s < 70)) | ((h >= 90) & (h <= 130) & (v > 90))
        
        # Silhouette is the complement of the sky
        silhouette = ~is_sky
        
        # Apply morphological operations to clean up leaves/background noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        silhouette = cv2.morphologyEx(silhouette.astype(np.uint8) * 255, cv2.MORPH_CLOSE, kernel)
        silhouette = cv2.morphologyEx(silhouette, cv2.MORPH_OPEN, kernel)
        
        return silhouette

    def run_voxel_carving(self, images):
        """
        Reconstruct a 3D point cloud of the tree using Silhouette Voxel Carving.
        Assumes cameras are placed in a circle around the tree.
        """
        num_views = len(images)
        if num_views == 0:
            raise ValueError("No images loaded for reconstruction.")
            
        print("Starting Voxel Carving reconstruction...")
        
        # Extract silhouettes
        silhouettes = []
        for name, img in images:
            sil = self.extract_silhouette(img)
            silhouettes.append(sil)
            
        img_h, img_w = images[0][1].shape[:2]
        
        # Define Bounding Box for the tree
        # Target is at (0, 0, 0)
        # Tree occupies x: [-2.0, 2.0], y: [0, 5.0], z: [-2.0, 2.0]
        # (Assuming up-axis is Y)
        x_min, x_max = -2.0, 2.0
        z_min, z_max = -2.0, 2.0
        y_min, y_max = 0.0, 5.0
        
        if self.up_axis == 'z':
            # Tree occupies x: [-2.0, 2.0], y: [-2.0, 2.0], z: [0, 5.0]
            y_min, y_max = -2.0, 2.0
            z_min, z_max = 0.0, 5.0
            
        # Create voxel grid coordinates
        res = self.voxel_resolution
        xs = np.linspace(x_min, x_max, res)
        ys = np.linspace(y_min, y_max, res)
        zs = np.linspace(z_min, z_max, res)
        
        # Generate 3D grid
        grid_x, grid_y, grid_z = np.meshgrid(xs, ys, zs, indexing='ij')
        voxels_3d = np.vstack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()]).T
        
        # Define simulated cameras around the center
        # Assuming circular camera path: distance = 5.0, height = 2.0 (pointing at center of the tree)
        cam_dist = 5.0
        cam_height = 2.2
        target = np.array([0.0, 2.0, 0.0]) if self.up_axis == 'y' else np.array([0.0, 0.0, 2.0])
        
        # Camera intrinsics (approximated)
        f = max(img_w, img_h) * 1.2
        cx, cy = img_w / 2.0, img_h / 2.0
        K = np.array([[f, 0, cx],
                      [0, f, cy],
                      [0, 0,  1]])
                      
        voxel_scores = np.zeros(len(voxels_3d))
        
        for i in range(num_views):
            # Calculate camera position
            angle = 2.0 * np.pi * i / num_views
            if self.up_axis == 'y':
                cam_pos = np.array([cam_dist * np.cos(angle), cam_height, cam_dist * np.sin(angle)])
            else:
                cam_pos = np.array([cam_dist * np.cos(angle), cam_dist * np.sin(angle), cam_height])
                
            # Compute Camera Extrinsics [R | t]
            # Forward vector (pointing from cam to target)
            forward = target - cam_pos
            forward /= np.linalg.norm(forward)
            
            # Up vector
            up = np.array([0.0, 1.0, 0.0]) if self.up_axis == 'y' else np.array([0.0, 0.0, 1.0])
            
            # Right vector
            right = np.cross(up, forward)
            right /= np.linalg.norm(right)
            
            # Recalculate up to ensure orthonormality
            up = np.cross(forward, right)
            
            # Rotation matrix R
            R = np.vstack([right, up, forward])
            
            # Translation vector t
            t = -R.dot(cam_pos)
            
            # Projection matrix P
            P = K.dot(np.hstack([R, t.reshape(3, 1)]))
            
            # Project voxels to image coordinates
            voxels_homogeneous = np.hstack([voxels_3d, np.ones((len(voxels_3d), 1))])
            projected = voxels_homogeneous.dot(P.T)
            
            # Normalize homogeneous coordinates
            u = projected[:, 0] / projected[:, 2]
            v = projected[:, 1] / projected[:, 2]
            
            # Check which voxels fall inside image bounds
            in_bounds = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h) & (projected[:, 2] > 0)
            
            # Check silhouette mask
            u_indices = np.clip(u[in_bounds].astype(int), 0, img_w - 1)
            v_indices = np.clip(v[in_bounds].astype(int), 0, img_h - 1)
            
            mask = silhouettes[i]
            inside_silhouette = mask[v_indices, u_indices] > 0
            
            # Increment score for voxels inside silhouette
            valid_indices = np.where(in_bounds)[0][inside_silhouette]
            voxel_scores[valid_indices] += 1
            
        # Select voxels that are visible in at least 'voxel_threshold' fraction of views
        threshold_views = int(num_views * self.voxel_threshold)
        kept_indices = np.where(voxel_scores >= threshold_views)[0]
        points = voxels_3d[kept_indices]
        
        print(f"Carved voxel cloud contains {len(points)} points out of {len(voxels_3d)} initial voxels.")
        return points

    def run_sfm(self, images):
        """
        Structure-from-Motion fallback logic.
        Uses SIFT feature matching and triangulation to create a sparse point cloud.
        """
        print("Starting SIFT SfM reconstruction...")
        sift = cv2.SIFT_create(nfeatures=2000)
        
        keypoints_list = []
        descriptors_list = []
        for name, img in images:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            kp, desc = sift.detectAndCompute(gray, None)
            keypoints_list.append(kp)
            descriptors_list.append(desc)
            
        # Match features between adjacent frames
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        
        all_3d_points = []
        
        # Initial intrinsic matrix guess
        img_h, img_w = images[0][1].shape[:2]
        f = max(img_w, img_h) * 1.2
        K = np.array([[f, 0, img_w/2.0],
                      [0, f, img_h/2.0],
                      [0, 0, 1]])
                      
        # Run match and triangulation pair-by-pair
        for idx in range(len(images) - 1):
            desc1 = descriptors_list[idx]
            desc2 = descriptors_list[idx+1]
            if desc1 is None or desc2 is None or len(desc1) < 10 or len(desc2) < 10:
                continue
                
            matches = flann.knnMatch(desc1, desc2, k=2)
            good_matches = []
            for m, n in matches:
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)
                    
            if len(good_matches) < 8:
                continue
                
            kp1 = keypoints_list[idx]
            kp2 = keypoints_list[idx+1]
            
            pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
            pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])
            
            # Find Essential matrix
            E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
            if E is None or E.shape != (3, 3):
                continue
                
            # Recover pose
            _, R, t, mask_pose = cv2.recoverPose(E, pts1, pts2, K, mask=mask)
            
            # Triangulate points
            # Camera 1 is [I | 0]
            P1 = K.dot(np.hstack([np.eye(3), np.zeros((3, 1))]))
            # Camera 2 is [R | t]
            P2 = K.dot(np.hstack([R, t.reshape(3, 1)]))
            
            pts1_norm = pts1[mask_pose.ravel() > 0]
            pts2_norm = pts2[mask_pose.ravel() > 0]
            
            if len(pts1_norm) < 4:
                continue
                
            pts4d = cv2.triangulatePoints(P1, P2, pts1_norm.T, pts2_norm.T)
            pts3d = (pts4d[:3] / pts4d[3]).T
            
            # Basic depth filter (keep points in front of cameras)
            valid_pts = (pts3d[:, 2] > 0.1) & (pts3d[:, 2] < 20.0) & (np.abs(pts3d[:, 0]) < 5.0) & (np.abs(pts3d[:, 1]) < 5.0)
            all_3d_points.append(pts3d[valid_pts])
            
        if len(all_3d_points) == 0:
            print("SfM yielded 0 points. Falling back to circular voxel carving.")
            return None
            
        points = np.vstack(all_3d_points)
        print(f"SfM point cloud contains {len(points)} raw points.")
        return points

    def clean_point_cloud(self, points):
        """
        Clean point cloud using Open3D statistical outlier removal.
        """
        if len(points) < 10:
            return points
            
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        
        # Remove outliers
        cl, ind = pcd.remove_statistical_outlier(nb_neighbors=25, std_ratio=1.2)
        cleaned_pcd = pcd.select_by_index(ind)
        
        return np.asarray(cleaned_pcd.points)

    def extract_skeleton(self, points):
        """
        Divide the point cloud along the vertical axis, cluster points in each slice,
        and connect clusters across slices to extract a hierarchical tree skeleton.
        """
        if len(points) < 50:
            print("Warning: Too few points for skeletonization.")
            return [], []
            
        # Determine Up-axis index
        up_idx = 1 if self.up_axis == 'y' else 2
        horiz_indices = [0, 2] if self.up_axis == 'y' else [0, 1]
        
        # Sort points by height
        heights = points[:, up_idx]
        h_min, h_max = np.min(heights), np.max(heights)
        
        # Filter ground level points (e.g. bottom 5% height) to clean up grass/bases
        ground_cutoff = h_min + (h_max - h_min) * 0.05
        points = points[points[:, up_idx] > ground_cutoff]
        
        heights = points[:, up_idx]
        h_min, h_max = np.min(heights), np.max(heights)
        
        print(f"Tree height bounds: {h_min:.2f} to {h_max:.2f}")
        
        # Define vertical slicing layers
        slice_edges = np.linspace(h_min, h_max, self.slices + 1)
        
        # Node tracking structure
        # A node is: {'id': int, 'pos': [x, y, z], 'radius': float, 'points_count': int, 'level': int}
        nodes = []
        node_id_counter = 0
        nodes_by_level = {} # level (slice index) -> list of nodes
        
        # Step 1: Clustering per slice
        for level in range(self.slices):
            h_start = slice_edges[level]
            h_end = slice_edges[level + 1]
            
            # Select points in this slice
            slice_points = points[(heights >= h_start) & (heights < h_end)]
            if len(slice_points) < 5:
                nodes_by_level[level] = []
                continue
                
            # Perform simple Leader clustering / DBSCAN-like grouping in horizontal plane
            slice_nodes = []
            pts_2d = slice_points[:, horiz_indices]
            
            unassigned = np.ones(len(slice_points), dtype=bool)
            
            while np.any(unassigned):
                # Start a new cluster with the first unassigned point
                idx = np.where(unassigned)[0][0]
                center_2d = pts_2d[idx]
                
                # Find all points within cluster_tolerance distance
                dists = np.linalg.norm(pts_2d - center_2d, axis=1)
                in_cluster = dists < self.cluster_tolerance
                
                # Select points belonging to this cluster
                cluster_pts = slice_points[in_cluster & unassigned]
                
                if len(cluster_pts) >= 4:  # Minimum points to form a valid branch segment
                    cluster_center = np.mean(cluster_pts, axis=0)
                    
                    # Estimate radius of the branch segment as standard deviation of horizontal points
                    h_std = np.std(cluster_pts[:, horiz_indices], axis=0)
                    radius = max(np.mean(h_std), 0.05) # Minimum 5cm branch radius
                    
                    # Create node
                    node = {
                        'id': node_id_counter,
                        'pos': cluster_center,
                        'radius': radius,
                        'points_count': len(cluster_pts),
                        'level': level
                    }
                    slice_nodes.append(node)
                    node_id_counter += 1
                    
                # Mark these points as assigned
                unassigned[in_cluster] = False
                
            nodes_by_level[level] = slice_nodes
            nodes.extend(slice_nodes)
            
        print(f"Generated {len(nodes)} skeleton nodes across {self.slices} slices.")
        
        # Step 2: Establish Connectivity (Hierarchical Tree Graph)
        edges = [] # List of tuples (parent_node_id, child_node_id)
        
        # Map nodes by id for quick lookup
        node_map = {n['id']: n for n in nodes}
        
        # For each node from level 1 up to self.slices-1
        for level in range(1, self.slices):
            current_nodes = nodes_by_level.get(level, [])
            if len(current_nodes) == 0:
                continue
                
            # Look for parents in previous levels (checking up to 3 levels back to bridge gaps)
            for node in current_nodes:
                best_parent_id = None
                min_dist = float('inf')
                
                for back_step in range(1, 4):
                    parent_level = level - back_step
                    if parent_level < 0:
                        break
                        
                    potential_parents = nodes_by_level.get(parent_level, [])
                    if len(potential_parents) == 0:
                        continue
                        
                    # Find closest parent node
                    for parent in potential_parents:
                        # Horizontal distance
                        dist_h = np.linalg.norm(node['pos'][horiz_indices] - parent['pos'][horiz_indices])
                        
                        # Distance constraint (branches shouldn't jump horizontally too far)
                        max_horizontal_jump = 0.4 + (level * 0.01) # Slightly larger tolerance for higher branches
                        if dist_h < max_horizontal_jump and dist_h < min_dist:
                            min_dist = dist_h
                            best_parent_id = parent['id']
                            
                    # If we found a good parent in this level, no need to go further back
                    if best_parent_id is not None:
                        break
                        
                if best_parent_id is not None:
                    edges.append((best_parent_id, node['id']))
                    
        # Filter disconnected small floating branches/nodes
        connected_node_ids = set()
        for p, c in edges:
            connected_node_ids.add(p)
            connected_node_ids.add(c)
            
        # Cleaned nodes and edges
        cleaned_nodes = [n for n in nodes if n['id'] in connected_node_ids]
        
        print(f"Cleaned skeleton contains {len(cleaned_nodes)} nodes and {len(edges)} branch segments.")
        return cleaned_nodes, edges

    def generate_cone_mesh(self, p1, p2, r1, r2, sections=12):
        """
        Creates a custom watertight cylinder/cone segment from p1 to p2 with tapered radius.
        """
        v = p2 - p1
        length = np.linalg.norm(v)
        if length < 1e-6:
            return None
            
        # Create coordinate frame orthoganal to direction vector
        axis = v / length
        if abs(axis[0]) < 0.9:
            ref = np.array([1.0, 0.0, 0.0])
        else:
            ref = np.array([0.0, 1.0, 0.0])
            
        u = np.cross(axis, ref)
        u /= np.linalg.norm(u)
        w = np.cross(axis, u)
        w /= np.linalg.norm(w)
        
        vertices = []
        # Generate ring at p1
        for i in range(sections):
            theta = 2.0 * np.pi * i / sections
            pos = p1 + r1 * (np.cos(theta) * u + np.sin(theta) * w)
            vertices.append(pos)
            
        # Generate ring at p2
        for i in range(sections):
            theta = 2.0 * np.pi * i / sections
            pos = p2 + r2 * (np.cos(theta) * u + np.sin(theta) * w)
            vertices.append(pos)
            
        p1_center_idx = 2 * sections
        p2_center_idx = 2 * sections + 1
        
        vertices.append(p1)
        vertices.append(p2)
        
        vertices = np.array(vertices)
        
        faces = []
        for i in range(sections):
            next_i = (i + 1) % sections
            # Side faces (2 triangles per quad)
            faces.append([i, next_i, i + sections])
            faces.append([next_i, next_i + sections, i + sections])
            
            # Cap faces
            faces.append([p1_center_idx, next_i, i]) # Bottom cap
            faces.append([p2_center_idx, i + sections, next_i + sections]) # Top cap
            
        return trimesh.Trimesh(vertices=vertices, faces=np.array(faces))

    def build_polygon_mesh(self, nodes, edges):
        """
        Constructs a watertight 3D mesh by connecting all skeleton edges using tapered cylinders.
        """
        if len(edges) == 0:
            print("No branch segments to reconstruct.")
            return None
            
        print("Constructing 3D branch meshes...")
        node_map = {n['id']: n for n in nodes}
        segment_meshes = []
        
        for parent_id, child_id in edges:
            p_node = node_map.get(parent_id)
            c_node = node_map.get(child_id)
            if p_node is None or c_node is None:
                continue
                
            p1 = p_node['pos']
            p2 = c_node['pos']
            
            # Taper radius (branches become thinner as height increases)
            r1 = p_node['radius']
            r2 = c_node['radius']
            
            # Smooth transition rule: Ensure child radius is not larger than parent's
            r2 = min(r2, r1)
            
            segment_mesh = self.generate_cone_mesh(p1, p2, r1, r2)
            if segment_mesh is not None:
                segment_meshes.append(segment_mesh)
                
        if len(segment_meshes) == 0:
            return None
            
        # Combine all segment meshes into a single scene
        full_mesh = trimesh.util.concatenate(segment_meshes)
        
        # Basic cleanup: remove duplicate vertices/faces
        full_mesh.merge_vertices()
        
        return full_mesh

    def save_ply_cloud(self, points, filename="points.ply"):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        o3d.io.write_point_cloud(filename, pcd)
        print(f"Saved point cloud to {filename}")

    def run(self):
        # 1. Load Images
        images = self.load_images()
        if len(images) == 0:
            print("Error: No images found. Exiting.")
            sys.exit(1)
            
        points = None
        
        # 2. Reconstruct Point Cloud
        if self.camera_mode == 'sfm':
            points = self.run_sfm(images)
            
        if points is None:
            # Fallback/Default: Circular Voxel Carving
            points = self.run_voxel_carving(images)
            
        # 3. Clean Point Cloud
        cleaned_points = self.clean_point_cloud(points)
        self.save_ply_cloud(cleaned_points, "reconstructed_points.ply")
        
        # 4. Extract Tree Skeleton
        nodes, edges = self.extract_skeleton(cleaned_points)
        
        # 5. Build and Export 3D Mesh
        mesh = self.build_polygon_mesh(nodes, edges)
        if mesh is not None:
            mesh.export(self.output_model)
            print(f"Successfully generated 3D tree mesh: {self.output_model}")
            print(f"Mesh stats: Vertices: {len(mesh.vertices)}, Faces: {len(mesh.faces)}")
        else:
            print("Failed to generate 3D mesh model.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="3D Tree Reconstruction Pipeline")
    parser.add_argument('--images_dir', type=str, required=True, help="Directory containing images of the tree")
    parser.add_argument('--output_model', type=str, default="output_tree.obj", help="Path to save the generated 3D OBJ file")
    parser.add_argument('--up_axis', type=str, default="y", choices=["y", "z"], help="Up-axis of the target coordinate system (default: y)")
    parser.add_argument('--slices', type=int, default=50, help="Number of vertical height slices for skeletonization")
    parser.add_argument('--voxel_res', type=int, default=80, help="Resolution of voxel grid for Voxel Carving (default: 80)")
    parser.add_argument('--camera_mode', type=str, default="circular", choices=["circular", "sfm"], help="Camera pose mode: circular (simulated) or sfm (feature match)")
    parser.add_argument('--cluster_tolerance', type=float, default=0.15, help="Cluster proximity tolerance for branch detection")
    parser.add_argument('--voxel_threshold', type=float, default=0.75, help="Fraction of views in which a voxel must project inside silhouette (default: 0.75)")
    
    args = parser.parse_args()
    
    reconstructor = TreeReconstructor(args)
    reconstructor.run()
