import numpy as np
import open3d as o3d


class ModelFreeCollisionDetector:
    """Model-free collision filtering on the observed cloud."""

    def __init__(self, scene_points, voxel_size=0.005):
        self.finger_width = 0.01
        self.finger_length = 0.06
        self.voxel_size = voxel_size
        scene_cloud = o3d.geometry.PointCloud()
        scene_cloud.points = o3d.utility.Vector3dVector(scene_points)
        scene_cloud = scene_cloud.voxel_down_sample(voxel_size)
        self.scene_points = np.array(scene_cloud.points)

    def detect(self, grasp_group, approach_dist=0.05, collision_thresh=0.01):
        approach_dist = max(approach_dist, self.finger_width)
        T = grasp_group.translations
        R = grasp_group.rotation_matrices
        heights = grasp_group.heights[:, np.newaxis]
        depths = grasp_group.depths[:, np.newaxis]
        widths = grasp_group.widths[:, np.newaxis]
        targets = self.scene_points[np.newaxis, :, :] - T[:, np.newaxis, :]
        targets = np.matmul(targets, R)

        ## collision detection
        # height mask
        mask1 = (targets[:, :, 2] > -heights / 2) & (targets[:, :, 2] < heights / 2)
        # left finger mask
        mask2 = (targets[:, :, 0] > depths - self.finger_length) & (targets[:, :, 0] < depths)
        mask3 = targets[:, :, 1] > -(widths / 2 + self.finger_width)
        mask4 = targets[:, :, 1] < -widths / 2
        # right finger mask
        mask5 = targets[:, :, 1] < (widths / 2 + self.finger_width)
        mask6 = targets[:, :, 1] > widths / 2
        # bottom mask
        mask7 = (targets[:, :, 0] <= depths - self.finger_length) & (
            targets[:, :, 0] > depths - self.finger_length - self.finger_width
        )
        # shifting mask
        mask8 = (targets[:, :, 0] <= depths - self.finger_length - self.finger_width) & (
            targets[:, :, 0] > depths - self.finger_length - self.finger_width - approach_dist
        )

        # get collision mask of each point
        left_mask = mask1 & mask2 & mask3 & mask4
        right_mask = mask1 & mask2 & mask5 & mask6
        bottom_mask = mask1 & mask3 & mask5 & mask7
        shifting_mask = mask1 & mask3 & mask5 & mask8
        global_mask = left_mask | right_mask | bottom_mask | shifting_mask

        # calculate equivalant volume of each part
        left_right_volume = (
            heights * self.finger_length * self.finger_width / (self.voxel_size**3)
        ).reshape(-1)
        bottom_volume = (
            heights * (widths + 2 * self.finger_width) * self.finger_width / (self.voxel_size**3)
        ).reshape(-1)
        shifting_volume = (
            heights * (widths + 2 * self.finger_width) * approach_dist / (self.voxel_size**3)
        ).reshape(-1)
        volume = left_right_volume * 2 + bottom_volume + shifting_volume

        # get collision iou of each part
        global_iou = global_mask.sum(axis=1) / (volume + 1e-6)

        # get collison mask
        collision_mask = global_iou > collision_thresh

        return collision_mask
