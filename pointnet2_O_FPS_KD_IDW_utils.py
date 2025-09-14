import torch
import torch.nn as nn
import torch.nn.functional as F
from time import time
import numpy as np
import heapq
from scipy.spatial import KDTree
import itertools

def timeit(tag, t):
    print("{}: {}s".format(tag, time() - t))
    return time()

def pc_normalize(pc):
    l = pc.shape[0]
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
    pc = pc / m
    return pc

def square_distance(src, dst):
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist

def index_points(points, idx):
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points

class PriorityNode:
    __slots__ = ['priority', 'node']
    def __init__(self, priority, node):
        self.priority = priority
        self.node = node
    def __lt__(self, other):
        return self.priority < other.priority

class OctreeNode:
    __slots__ = ['center', 'size', 'depth', 'children', 'indices', 'points', 'id']
    def __init__(self, center, size, points, indices, depth=0, max_depth=6, max_points=16):
        self.center = np.array(center)
        self.size = size
        self.depth = depth
        self.children = []
        self.indices = indices
        self.points = points
        self.id = id(self)
        if depth < max_depth and len(indices) > max_points:
            self.subdivide(max_depth, max_points)

    def subdivide(self, max_depth, max_points):
        child_size = self.size / 2
        offsets = np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
                            [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]])
        all_pts = self.points[self.indices]
        for offset in offsets:
            child_center = self.center + offset * child_size / 2
            mask = np.all(np.abs(all_pts - child_center) <= child_size / 2, axis=1)
            child_indices = self.indices[mask]
            if child_indices.size:
                self.children.append(OctreeNode(
                    child_center, child_size, self.points,
                    child_indices, self.depth + 1, max_depth, max_points
                ))

def octree_fps(points, n_samples, max_depth=4, max_points=16):
    points = np.asarray(points)
    valid_mask = np.all(np.isfinite(points), axis=1)
    points = points[valid_mask]
    points = np.unique(points, axis=0)
    n_points = points.shape[0]

    if n_points == 0:
        return np.zeros(n_samples, dtype=int)
    center = np.mean(points, axis=0)
    size = np.max(np.ptp(points, axis=0))
    root = OctreeNode(center, size, points, np.arange(n_points), 0, max_depth, max_points)
    start_idx = np.random.randint(n_points)
    sample_indices = [start_idx]
    sampled_points = [points[start_idx]]

    def batch_bbox_min_dist(test_points, bbox_min, bbox_max):
        clipped = np.clip(test_points, bbox_min, bbox_max)
        return np.linalg.norm(test_points - clipped, axis=1)
    tie_breaker = itertools.count()
    for _ in range(1, n_samples):
        d_current = 0.0
        best_idx = -1
        queue = []
        heapq.heappush(queue, PriorityNode(-np.inf, root))
        while queue:
            node_item = heapq.heappop(queue)
            node = node_item.node
            bbox_min = node.center - node.size / 2
            bbox_max = node.center + node.size / 2
            dists = batch_bbox_min_dist(np.array(sampled_points), bbox_min, bbox_max)
            d_node = np.max(dists)

            if d_node < d_current:
                continue
            if node.children:
                for child in node.children:
                    heapq.heappush(queue, PriorityNode(-d_node, child))
            else:
                pts = points[node.indices]
                dists = np.linalg.norm(pts[:, np.newaxis] - sampled_points, axis=2)
                min_dists = np.min(dists, axis=1)
                max_dist_in_node = np.max(min_dists)

                if max_dist_in_node > d_current:
                    d_current = max_dist_in_node
                    best_idx = node.indices[np.argmax(min_dists)]
        if best_idx != -1:
            sample_indices.append(best_idx)
            sampled_points.append(points[best_idx])
        else:
            remaining_indices = list(set(range(n_points)) - set(sample_indices))
            if remaining_indices:
                best_idx = np.random.choice(remaining_indices)
                sample_indices.append(best_idx)
                sampled_points.append(points[best_idx])
    return np.array(sample_indices)

def farthest_point_sample(xyz, npoint, octree_depth=4):
    B, N, _ = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=xyz.device)
    for i in range(B):
        points = xyz[i].cpu().numpy()
        sampled_indices = octree_fps(points, npoint, max_depth=octree_depth)
        centroids[i] = torch.tensor(sampled_indices, device=xyz.device)
    return centroids

def query_ball_point(radius, nsample, xyz, new_xyz):
    """
    Input:
        radius: local region radius
        nsample: max sample number in local region
        xyz: all points, [B, N, 3]
        new_xyz: query points, [B, S, 3]
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    return group_idx

def sample_and_group(npoint, radius, nsample, xyz, points, returnfps=False, octree_depth=4):
    """
    Input:
        npoint:
        radius:
        nsample:
        xyz: input points position data, [B, N, 3]
        points: input points data, [B, N, D]
    Return:
        new_xyz: sampled points position data, [B, npoint, nsample, 3]
        new_points: sampled points data, [B, npoint, nsample, 3+D]
    """
    B, N, C = xyz.shape
    S = npoint
    fps_idx = farthest_point_sample(xyz, npoint, octree_depth) # [B, npoint, C]
    new_xyz = index_points(xyz, fps_idx)
    idx = query_ball_point(radius, nsample, xyz, new_xyz)
    grouped_xyz = index_points(xyz, idx) # [B, npoint, nsample, C]
    grouped_xyz_norm = grouped_xyz - new_xyz.view(B, S, 1, C)

    if points is not None:
        grouped_points = index_points(points, idx)
        new_points = torch.cat([grouped_xyz_norm, grouped_points], dim=-1) # [B, npoint, nsample, C+D]
    else:
        new_points = grouped_xyz_norm
    if returnfps:
        return new_xyz, new_points, grouped_xyz, fps_idx
    else:
        return new_xyz, new_points

def sample_and_group_all(xyz, points):
    """
    Input:
        xyz: input points position data, [B, N, 3]
        points: input points data, [B, N, D]
    Return:
        new_xyz: sampled points position data, [B, 1, 3]
        new_points: sampled points data, [B, 1, N, 3+D]
    """
    device = xyz.device
    B, N, C = xyz.shape
    new_xyz = torch.zeros(B, 1, C).to(device)
    grouped_xyz = xyz.view(B, 1, N, C)
    if points is not None:
        new_points = torch.cat([grouped_xyz, points.view(B, 1, N, -1)], dim=-1)
    else:
        new_points = grouped_xyz
    return new_xyz, new_points

class PointNetSetAbstraction(nn.Module):
    def __init__(self, npoint, radius, nsample, in_channel, mlp, group_all, octree_depth=4):
        super(PointNetSetAbstraction, self).__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel
        self.group_all = group_all
        self.octree_depth = octree_depth

    def forward(self, xyz, points):
        """
        Input:
            xyz: input points position data, [B, C, N]
            points: input points data, [B, D, N]
        Return:
            new_xyz: sampled points position data, [B, C, S]
            new_points_concat: sample points feature data, [B, D', S]
        """
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)

        if self.group_all:
            new_xyz, new_points = sample_and_group_all(xyz, points)
        else:
            new_xyz, new_points = sample_and_group(self.npoint, self.radius, self.nsample, xyz, points)
        new_points = new_points.permute(0, 3, 2, 1)
        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points =  F.relu(bn(conv(new_points)))

        new_points = torch.max(new_points, 2)[0]
        new_xyz = new_xyz.permute(0, 2, 1)
        return new_xyz, new_points

class PointNetSetAbstractionMsg_OCTREEFPS(nn.Module):
    def __init__(self, npoint, radius_list, nsample_list, in_channel, mlp_list, octree_depth=4):
        super(PointNetSetAbstractionMsg_OCTREEFPS, self).__init__()
        self.npoint = npoint
        self.radius_list = radius_list
        self.nsample_list = nsample_list
        self.conv_blocks = nn.ModuleList()
        self.bn_blocks = nn.ModuleList()
        self.octree_depth = octree_depth

        for i in range(len(mlp_list)):
            convs = nn.ModuleList()
            bns = nn.ModuleList()
            last_channel = in_channel + 3
            for out_channel in mlp_list[i]:
                convs.append(nn.Conv2d(last_channel, out_channel, 1))
                bns.append(nn.BatchNorm2d(out_channel))
                last_channel = out_channel
            self.conv_blocks.append(convs)
            self.bn_blocks.append(bns)

    def forward(self, xyz, points):
        """
        Input:
            xyz: input points position data, [B, C, N]
            points: input points data, [B, D, N]
        Return:
            new_xyz: sampled points position data, [B, C, S]
            new_points_concat: sample points feature data, [B, D', S]
        """
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)

        B, N, C = xyz.shape
        S = self.npoint
        new_xyz = index_points(xyz, farthest_point_sample(xyz,  self.npoint, self.octree_depth))
        new_points_list = []
        for i, radius in enumerate(self.radius_list):
            K = self.nsample_list[i]
            group_idx = query_ball_point(radius, K, xyz, new_xyz)
            grouped_xyz = index_points(xyz, group_idx)
            grouped_xyz -= new_xyz.view(B, S, 1, C)
            if points is not None:
                grouped_points = index_points(points, group_idx)
                grouped_points = torch.cat([grouped_points, grouped_xyz], dim=-1)
            else:
                grouped_points = grouped_xyz

            grouped_points = grouped_points.permute(0, 3, 2, 1)
            for j in range(len(self.conv_blocks[i])):
                conv = self.conv_blocks[i][j]
                bn = self.bn_blocks[i][j]
                grouped_points =  F.relu(bn(conv(grouped_points)))
            new_points = torch.max(grouped_points, 2)[0]
            new_points_list.append(new_points)

        new_xyz = new_xyz.permute(0, 2, 1)
        new_points_concat = torch.cat(new_points_list, dim=1)
        return new_xyz, new_points_concat

class KDIDWInterpolator:
    def __init__(self, p=2.0, k=10):
        self.p = p
        self.k = k
        self.tree = None
        self.features = None
    def fit(self, points, features):
        self.tree = KDTree(points)
        self.features = features
    def predict(self, query_points):
        distances, indices = self.tree.query(query_points, k=self.k)

        if self.k == 1:
            distances = distances[:, np.newaxis]
            indices = indices[:, np.newaxis]
        distances = np.maximum(distances, 1e-12)
        weights = 1.0 / (distances ** self.p)

        normalized_weights = weights / np.sum(weights, axis=1, keepdims=True)
        interpolated_features = np.sum(
            normalized_weights[:, :, np.newaxis] * self.features[indices],
            axis=1
        )
        return interpolated_features

class PointNetFeaturePropagation_KDIDW(nn.Module):
    def __init__(self, in_channel, mlp, k=10, p=2.0):
        super(PointNetFeaturePropagation_KDIDW, self).__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel

        self.k = k
        self.p = p
        self.interpolator = KDIDWInterpolator(p=p, k=k)

    def forward(self, xyz1, xyz2, points1, points2):
        """
        Input:
            xyz1: input points position data, [B, C, N]
            xyz2: sampled input points position data, [B, C, S]
            points1: input points data, [B, D, N]
            points2: input points data, [B, D, S]
        Return:
            new_points: upsampled points data, [B, D', N]
        """
        xyz1 = xyz1.permute(0, 2, 1)
        xyz2 = xyz2.permute(0, 2, 1)

        points2 = points2.permute(0, 2, 1)
        B, N, C = xyz1.shape
        _, S, _ = xyz2.shape

        if S == 1:
            interpolated_points = points2.repeat(1, N, 1)
        else:
            interpolated_points_list = []
            for i in range(B):
                xyz2_np = xyz2[i].detach().cpu().numpy()
                points2_np = points2[i].detach().cpu().numpy()
                xyz1_np = xyz1[i].detach().cpu().numpy()
                self.interpolator.fit(xyz2_np, points2_np)
                interpolated_np = self.interpolator.predict(xyz1_np)
                interpolated_points_list.append(torch.from_numpy(interpolated_np).float().to(xyz1.device))

            interpolated_points = torch.stack(interpolated_points_list, dim=0)

        if points1 is not None:
            points1 = points1.permute(0, 2, 1)
            new_points = torch.cat([points1, interpolated_points], dim=-1)
        else:
            new_points = interpolated_points

        new_points = new_points.permute(0, 2, 1)
        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points = F.relu(bn(conv(new_points)))
        return new_points

class Conv(nn.Module):
    # Standard convolution
    def __init__(self, c1, c2, k=1):  # ch_in, ch_out, kernel, stride, padding, groups
        super(Conv, self).__init__()
        self.conv = nn.Conv2d(c1, c2, k)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def fuseforward(self, x):
        return self.act(self.conv(x))

