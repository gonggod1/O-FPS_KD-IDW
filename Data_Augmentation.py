import numpy as np
from scipy.spatial.transform import Rotation as R
import open3d as o3d
import os
import random

def deer_morphology_augmentation(points, labels):

    points = points.copy()
    labels = labels.copy()

    segment_scales = {
        1: [1, 1],
        2: [1, 1],
        3: [1, 1],
        4: [1, 1],
        5: [1, 1],
        6: [1, 1],
        7: [1, 1],
        8: [1, 1],
        9: [1, 1]
    }

    for seg_id, scale_range in segment_scales.items():
        mask = (labels == seg_id)
        if np.any(mask):
            scale = np.random.uniform(scale_range[0], scale_range[1], 3)
            points[mask] *= scale

    if 3 in labels or 4 in labels or 5 in labels:
        spine_indices = np.where((labels >= 3) & (labels <= 5))[0]
        spine_points = points[spine_indices]
        if len(spine_points) > 10:
            z_min, z_max = spine_points[:, 2].min(), spine_points[:, 2].max()
            z_range = z_max - z_min
            if z_range > 1e-6:
                for idx, pt in zip(spine_indices, spine_points):
                    wave_factor = 0.1 * np.sin(3 * np.pi * (pt[2] - z_min) / z_range)
                    points[idx] += np.array([wave_factor, 0, 0])


    if labels>=6 in labels:
        leg_indices = np.where(labels >= 6)[0]
        leg_points = points[leg_indices]

        if len(leg_points) > 5:
            axis = np.random.choice(['x', 'y', 'z'])
            angle = np.random.uniform(-15, 15)

            r = R.from_euler(axis, angle, degrees=True)
            rotation_matrix = r.as_matrix()

            centroid = np.mean(leg_points, axis=0)
            leg_points_centered = leg_points - centroid
            rotated_points = leg_points_centered @ rotation_matrix + centroid
            points[leg_indices] = rotated_points

    if 1 in labels:
        head_indices = np.where(labels == 1)[0]
        head_points = points[head_indices]

        if len(head_points) > 3:
            rot_angles = np.random.uniform(-10, 10, 3)
            r = R.from_euler('xyz', rot_angles, degrees=True)
            rotation_matrix = r.as_matrix()

            neck_indices = np.where(labels == 2)[0]
            if len(neck_indices) > 0:
                neck_joint = np.mean(points[neck_indices], axis=0)
            else:
                neck_joint = np.mean(head_points, axis=0)

            head_points_centered = head_points - neck_joint
            rotated_points = head_points_centered @ rotation_matrix + neck_joint
            points[head_indices] = rotated_points

    return points, labels


def load_point_cloud(file_path):
    data = np.loadtxt(file_path)
    points = data[:, :3]
    labels = data[:, 3].astype(int)
    return points, labels

def visualize_point_cloud(points, labels, title="Point Cloud"):

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    colors = np.zeros((len(points), 3))
    color_map = {
        0: [0.5, 0.5, 0.5],
        1: [1, 0, 0],
        2: [1, 0.5, 0],
        3: [0, 1, 0],
        4: [0, 0.8, 0],
        5: [0, 0.6, 0],
        6: [0, 0, 1],
        7: [0, 0, 1],
        8: [0, 0, 1],
        9: [0, 0, 1]
    }

    for label, color in color_map.items():
        mask = (labels == label)
        colors[mask] = color

    pcd.colors = o3d.utility.Vector3dVector(colors)

    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)

    o3d.visualization.draw_geometries([pcd, coord_frame], window_name=title)

def save_point_cloud(points, labels, file_path):
    data = np.hstack((points, labels.reshape(-1, 1)))

    np.savetxt(file_path, data, fmt='%.6f %.6f %.6f %d')

def main():
    os.makedirs("output", exist_ok=True)
    input_file = "your_point_cloud_data.txt"
    points, labels = load_point_cloud(input_file)

    save_point_cloud(points, labels, "output/original_deer.txt")

    visualize_point_cloud(points, labels, "Original Deer")

    augmented_points, augmented_labels = deer_morphology_augmentation(points, labels)

    save_point_cloud(augmented_points, augmented_labels, "output/augmented_deer.txt")

    visualize_point_cloud(augmented_points, augmented_labels, "Augmented Deer")

    num_augmentations = 9
    for i in range(num_augmentations):

        aug_points, aug_labels = deer_morphology_augmentation(points, labels)

        save_point_cloud(aug_points, aug_labels, f"output/augmented_deer_{i + 1}.txt")

        if i == 0:
            visualize_point_cloud(aug_points, aug_labels, f"Augmented Sample {i + 1}")

if __name__ == "__main__":
    main()