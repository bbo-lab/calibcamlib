import numpy as np


def get_line_dist(r1, e1, r2, e2):
    n = np.cross(e1, e2)
    return np.abs(np.sum(n * (r1 - r2)))


def intersect(bases, vecs):
    """
    Compute the intersection point of a set of lines in an arbitrary-dimensional space.

    Each line is defined by a base point and a direction vector.
    The function calculates the intersection point by projecting the base points onto
    the null spaces of the direction vectors, then solving the resulting linear system.

    Parameters:
    -----------
    bases : numpy.ndarray
        An array of shape (n, d) where each row represents the base point of a line in d-dimensional space.
    vecs : numpy.ndarray
        An array of shape (n, d) where each row represents the direction vector of a line in d-dimensional space.

    Returns:
    --------
    numpy.ndarray
        A 1D array of shape (d,) representing the intersection point of the lines.
        If the input data is invalid, or if the lines do not intersect uniquely,
        the function returns an array filled with NaN.
    """
    bases = np.asarray(bases)
    vecs = np.asarray(vecs)
    ray_ok = ~np.any(np.isnan(bases) | np.isnan(vecs), axis=-1)
    if bases.ndim == 2:
        bases = bases[ray_ok]
        vecs = vecs[ray_ok]
        n = bases.shape[0]
        d = bases.shape[1]
        if n < 2:
            return np.full(d, fill_value=np.nan)

        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)  # Normalize vecs

        M_sum = np.eye(vecs.shape[1]) * n - np.einsum('ki,kj->ij', vecs, vecs)  # Shape: (d, d)
        # Check rank
        if np.linalg.det(M_sum) < 1e-10:
            return np.full(d, fill_value=np.nan)

        Mbase_sum = np.sum(bases,axis=0) - np.dot(np.einsum('ij,ij->i',vecs, bases),vecs)  # Shape: (d)
        return np.linalg.solve(M_sum, Mbase_sum)
    else:
        bases = np.where(ray_ok[..., None], bases, 0)
        vecs = np.where(ray_ok[..., None], vecs, 0)
        vecs_norm = np.linalg.norm(vecs, axis=-1, keepdims=True)
        np.divide(vecs, vecs_norm, where=vecs_norm > 0, out=vecs)
        valid_counts = np.count_nonzero(ray_ok, axis=-1, keepdims=True)
        identity = np.eye(vecs.shape[-1])[None, :, :]  # Shape (1, d, d)
        M_sum = valid_counts[:, None] * identity - np.einsum('mij,mik->mjk', vecs, vecs)

        non_singular_mask = ~(np.linalg.det(M_sum) < 1e-10)

        proj = np.einsum('mij,mij->mi', vecs, bases)[..., None] * vecs
        Mbase_sum = np.sum(bases - proj, axis=1)

        intersections = np.full((M_sum.shape[0], vecs.shape[-1]), np.nan)
        intersections[non_singular_mask] = np.linalg.solve(M_sum[non_singular_mask], Mbase_sum[non_singular_mask][..., np.newaxis])[...,0]
        return intersections


def closest_points_between_line_pairs(position_a, direction_a, position_b, direction_b):
    """
    Closest approach of two lines, a and b, for any number of such pairs.

    All arguments are (..., 3) and are broadcast against each other. For every line of one set against every line
    of another, add axes: direction_a[:, np.newaxis], direction_b[np.newaxis]. For the point where more than two
    lines meet, see intersect.

    The same function with the same name is proposed for bbo.geometry (there with more options); once bbo has it,
    this one can be replaced by it.

    :param position_a, position_b: a point on each line
    :param direction_a, direction_b: unit vectors
    :return: (point_a, point_b, t_a, t_b): the points position + t * direction on each line that are closest to the
        other line, shapes (..., 3), (..., 3), (...), (...). Negative t: behind the position. NaN for parallel lines.
    """
    position_a, direction_a = np.asarray(position_a), np.asarray(direction_a)
    position_b, direction_b = np.asarray(position_b), np.asarray(direction_b)
    w = position_a - position_b
    ab = np.sum(direction_a * direction_b, axis=-1)
    aw = np.sum(direction_a * w, axis=-1)
    bw = np.sum(direction_b * w, axis=-1)
    denominator = 1 - ab * ab
    denominator = np.where(denominator > 1e-12, denominator, np.nan)
    t_a = (ab * bw - aw) / denominator
    t_b = (bw - ab * aw) / denominator
    return (position_a + t_a[..., np.newaxis] * direction_a, position_b + t_b[..., np.newaxis] * direction_b,
            t_a, t_b)


def triangulate_bundles(origins, directions, linedist_thres, cluster_dist=None, min_cams=2, exclusive=True,
                        max_points=None):
    """
    Triangulates points from rays of several cameras, without knowing which rays belong to the same point.

    1. For every pair of cameras, every pair of rays that pass each other closer than linedist_thres, in front of
       both cameras, gives a candidate point (middle of the closest approach).
    2. Candidates closer than cluster_dist are the same point: a point seen by k cameras gives k (k - 1) / 2
       candidates in the same place.
    3. Each point is intersected again from all its rays (of a camera with several rays in the cluster, the one
       closest to it; rays further than linedist_thres from the result are dropped).
    4. Points are sorted by the number of cameras that see them, then by how well their rays meet. With
       `exclusive`, a ray is only used for the best point that claims it. This removes most ghost points (two
       rays of different points that happen to pass each other), which are supported by fewer cameras than the
       real points they borrow their rays from.

    :param origins: (n_cams, 3) camera positions
    :param directions: per camera, (n_i, 3) ray directions (any length; may be empty)
    :param linedist_thres: max distance of two rays that may see the same point
    :param cluster_dist: candidates closer than this are one point (default: linedist_thres)
    :param min_cams: min number of cameras that have to see a point
    :param exclusive: use every ray for at most one point
    :param max_points: return at most this many points (the best ones)
    :return: points (K, 3), ray_idx (K, n_cams) index of the ray of each camera used for the point (-1: none),
        residual (K,) rms distance of the used rays from the point
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    origins = np.asarray(origins, dtype=float)
    n_cams = len(origins)
    cluster_dist = linedist_thres if cluster_dist is None else cluster_dist
    empty = np.zeros((0, 3)), np.zeros((0, n_cams), dtype=int), np.zeros(0)
    rays = []
    for d in directions:
        d = np.asarray(d, dtype=float).reshape(-1, 3)
        rays.append(d / np.linalg.norm(d, axis=1, keepdims=True))

    # 1. candidates from all pairs of cameras
    cand, cand_rays = [], []
    cams = [i for i in range(n_cams) if len(rays[i])]
    for ii, i in enumerate(cams):
        for j in cams[ii + 1:]:
            # every ray of camera i with every ray of camera j
            p_i, p_j, s, u = closest_points_between_line_pairs(origins[i], rays[i][:, np.newaxis, :],
                                                               origins[j], rays[j][np.newaxis, :, :])
            with np.errstate(invalid='ignore'):
                ok = (np.linalg.norm(p_i - p_j, axis=-1) < linedist_thres) & (s > 0) & (u > 0)
            a, b = np.nonzero(ok)
            if len(a):
                cand.append(0.5 * (p_i[a, b] + p_j[a, b]))
                cand_rays.append(np.stack((np.full(len(a), i), a, np.full(len(a), j), b), axis=1))
    if not cand:
        return empty
    cand, cand_rays = np.concatenate(cand), np.concatenate(cand_rays)

    # 2. clusters of candidates
    if len(cand) > 1:
        close = np.linalg.norm(cand[:, np.newaxis, :] - cand[np.newaxis, :, :], axis=-1) < cluster_dist
        n_clusters, label = connected_components(csr_matrix(close), directed=False)
    else:
        n_clusters, label = 1, np.zeros(1, dtype=int)

    # 3. one point per cluster, from all its rays
    points, ray_idx, residual = [], [], []
    for k in range(n_clusters):
        members = cand_rays[label == k]
        center = cand[label == k].mean(axis=0)
        idx = np.full(n_cams, -1)
        for i_cam in np.unique(members[:, (0, 2)]):
            r = np.unique(np.concatenate((members[members[:, 0] == i_cam, 1], members[members[:, 2] == i_cam, 3])))
            if len(r) > 1:  # several rays of one camera: the one that passes the cluster closest
                v = center - origins[i_cam]
                r = r[[np.argmin(np.linalg.norm(v - (rays[i_cam][r] @ v)[:, np.newaxis] * rays[i_cam][r], axis=1))]]
            idx[i_cam] = r[0]
        for _ in range(2):  # second pass without the rays that do not meet the others
            used = np.flatnonzero(idx >= 0)
            if len(used) < max(min_cams, 2):
                break
            dirs = np.array([rays[c][idx[c]] for c in used])
            x = intersect(origins[used], dirs)
            if np.any(np.isnan(x)):
                used = used[:0]
                break
            v = x - origins[used]
            dist = np.linalg.norm(v - np.sum(v * dirs, axis=1, keepdims=True) * dirs, axis=1)
            if np.all(dist < linedist_thres):
                points.append(x)
                ray_idx.append(idx.copy())
                residual.append(np.sqrt(np.mean(dist ** 2)))
                break
            idx[used[dist >= linedist_thres]] = -1
    if not points:
        return empty
    points, ray_idx, residual = np.array(points), np.array(ray_idx), np.array(residual)

    # 4. best points first; every ray for one point only
    order = np.lexsort((residual, -np.count_nonzero(ray_idx >= 0, axis=1)))
    points, ray_idx, residual = points[order], ray_idx[order], residual[order]
    if exclusive:
        taken = [np.zeros(len(r), dtype=bool) for r in rays]
        keep = np.zeros(len(points), dtype=bool)
        for k in range(len(points)):
            used = np.flatnonzero(ray_idx[k] >= 0)
            free = np.array([not taken[c][ray_idx[k, c]] for c in used])
            if np.count_nonzero(free) < max(min_cams, 2):
                continue
            if not np.all(free):  # the point keeps the rays that are still free
                ray_idx[k, used[~free]] = -1
                used = used[free]
                dirs = np.array([rays[c][ray_idx[k, c]] for c in used])
                x = intersect(origins[used], dirs)
                if np.any(np.isnan(x)):
                    continue
                v = x - origins[used]
                dist = np.linalg.norm(v - np.sum(v * dirs, axis=1, keepdims=True) * dirs, axis=1)
                if np.any(dist >= linedist_thres):
                    continue
                points[k], residual[k] = x, np.sqrt(np.mean(dist ** 2))
            for c in used:
                taken[c][ray_idx[k, c]] = True
            keep[k] = True
        points, ray_idx, residual = points[keep], ray_idx[keep], residual[keep]
        order = np.lexsort((residual, -np.count_nonzero(ray_idx >= 0, axis=1)))
        points, ray_idx, residual = points[order], ray_idx[order], residual[order]
    if max_points is not None:
        points, ray_idx, residual = points[:max_points], ray_idx[:max_points], residual[:max_points]
    return points, ray_idx, residual


def calc_3derr(X, P, V) -> (float, np.ndarray):
    """Return the sum of the squared distances of points from lines
    :param X: N_POINTSx3 array of points
    :param P: N_LINESx3 array of points on the lines
    :param V: N_LINESx3 array of line directions
    :return: float of the sum of the squared distances
    :return: (N_POINTS, N_LINES,) array of distances
    """
    dists = np.zeros(shape=(X.shape[0], P.shape[0]))

    for i, p in enumerate(P):
        dists[:, i] = calc_min_line_point_dist(X, p, V[i])

    return np.nansum(dists ** 2), dists


def calc_min_line_point_dist(x, p, v) -> np.ndarray:
    """Return the minimum distances of points from a line
    :param x: Nx3 array of points
    :param p: (3,) array of a point on the line
    :param v: (3,) array of the direction of the line
    :return: (N,) array of distances
    """

    p = p[np.newaxis, :]
    v = v[np.newaxis, :]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    d = x - p
    proj_vecs = d - np.sum(d * v, axis=1, keepdims=True) * v
    dists = np.linalg.norm(proj_vecs, axis=1)
    return dists
