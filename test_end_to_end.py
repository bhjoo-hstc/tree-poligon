import os
import cv2
import numpy as np
import sys
import glob
from reconstruct import TreeReconstructor

class DummyArgs:
    def __init__(self, images_dir, output_model):
        self.images_dir = images_dir
        self.output_model = output_model
        self.slices = 25
        self.up_axis = "y"
        self.voxel_res = 50
        self.camera_mode = "circular"
        self.cluster_tolerance = 0.2
        self.voxel_threshold = 0.65

def draw_projected_tree_silhouette(width, height, angle, cam_dist=5.0, cam_height=2.2):
    """
    Simulates a camera looking at the origin, and projects a simple 3D tree shape
    onto a 2D image plane to create a synthetic silhouette.
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    
    # 3D points representing the tree skeleton
    # Main trunk
    trunk_pts = [np.array([0.0, y, 0.0]) for y in np.linspace(0.0, 2.0, 50)]
    # Left branch
    l_branch_pts = [np.array([t * 0.7, 2.0 + t * 1.3, 0.0]) for t in np.linspace(0.0, 1.0, 30)]
    # Right branch
    r_branch_pts = [np.array([-t * 0.7, 2.0 + t * 1.3, 0.0]) for t in np.linspace(0.0, 1.0, 30)]
    
    # Camera extrinsic matrix
    cam_pos = np.array([cam_dist * np.cos(angle), cam_height, cam_dist * np.sin(angle)])
    target = np.array([0.0, 2.0, 0.0])
    
    forward = target - cam_pos
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(up, forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    
    R = np.vstack([right, up, forward])
    t = -R.dot(cam_pos)
    
    # Intrinsic matrix
    f = max(width, height) * 1.2
    K = np.array([[f, 0, width/2.0],
                  [0, f, height/2.0],
                  [0, 0, 1]])
                  
    P = K.dot(np.hstack([R, t.reshape(3, 1)]))
    
    def project_and_draw(pts, radius_func, color):
        for i, pt in enumerate(pts):
            pt_h = np.array([pt[0], pt[1], pt[2], 1.0])
            proj = P.dot(pt_h)
            if proj[2] <= 0:
                continue
            u = int(proj[0] / proj[2])
            v = int(proj[1] / proj[2])
            
            # Map thickness to 2D pixel radius
            r_3d = radius_func(i)
            # Appoximate pixel radius
            r_px = int(r_3d * f / proj[2])
            r_px = max(r_px, 2)
            
            if 0 <= u < width and 0 <= v < height:
                cv2.circle(img, (u, v), r_px, color, -1)
                
    # Draw tree components (colored brown/green so our color segmenter detects it!)
    # Trunk (thick)
    project_and_draw(trunk_pts, lambda i: 0.22 * (1.0 - 0.1 * (i/50.0)), (25, 80, 120)) # BGR: Brownish
    # Left Branch
    project_and_draw(l_branch_pts, lambda i: 0.14 * (1.0 - 0.2 * (i/30.0)), (40, 120, 40)) # BGR: Greenish
    # Right Branch
    project_and_draw(r_branch_pts, lambda i: 0.14 * (1.0 - 0.2 * (i/30.0)), (40, 120, 40)) # BGR: Greenish
    
    # Clean sky color (light blue background)
    # The mask in reconstruct.py considers (v > 150 & s < 70) or (h >= 90 & h <= 130 & v > 90) as sky.
    # Let's paint the background sky-blue.
    sky_mask = np.all(img == [0, 0, 0], axis=-1)
    img[sky_mask] = [240, 210, 180] # BGR: Sky blue/grey
    
    return img

def run_end_to_end_test():
    images_dir = "mock_images"
    os.makedirs(images_dir, exist_ok=True)
    
    print("Generating synthetic camera views...")
    num_views = 12
    for i in range(num_views):
        angle = 2.0 * np.pi * i / num_views
        img = draw_projected_tree_silhouette(640, 480, angle)
        filename = os.path.join(images_dir, f"view_{i:02d}.jpg")
        cv2.imwrite(filename, img)
        
    print(f"Generated {num_views} mock images in {images_dir}/")
    
    # Run the full pipeline
    output_model = "output_tree.obj"
    args = DummyArgs(images_dir, output_model)
    reconstructor = TreeReconstructor(args)
    
    print("Executing reconstructor pipeline...")
    reconstructor.run()
    
    # Check output
    assert os.path.exists(output_model), "Failed to generate output OBJ file!"
    print(f"Verified: {output_model} has been successfully generated.")
    
    # Clean up mock images directory
    for f in glob.glob(os.path.join(images_dir, "*")):
        os.remove(f)
    os.rmdir(images_dir)
    print("Cleaned up mock images.")
    print("End-to-End Integration Test Passed!")

if __name__ == '__main__':
    run_end_to_end_test()
