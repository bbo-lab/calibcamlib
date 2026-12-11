from copy import deepcopy

import warnings
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares
import yaml
from calibcamlib import Camera
from calibcamlib.helper import intersect, get_line_dist, triangulate_bundles
from calibcamlib.yaml_helper import collection_to_array
from collections.abc import Iterable
from bbo.geometry import Line, RigidTransform, AffineTransformation, Reflection
from bbo import vectorlib
import logging

logger = logging.getLogger(__name__)


# R,t are world->cam
class Camerasystem:
    def __init__(self, unit=None, xp=None):
        self.cameras = list()
        self.unit = unit
        self.xp = xp

    def get_xp(self):
        if self.xp is None:
            return np
        else:
            return self.xp

    def convert(self, xp, dtype=None):
        if self.get_xp() == xp:
            return self
        cs_new = Camerasystem(unit=self.unit, xp=xp)
        for cam in self.cameras:
            cs_new.cameras.append(vectorlib.convert(cam, xp, dtype=dtype))
        return cs_new

    def add_camera(self, A, k, rotmat, t, xi=0, projection_model='perspective'):
        self.cameras.append({'camera': Camera(A, k, xi=xi, projection_model=projection_model), 'R': rotmat, 't': t})

    def get_cam_as_dict(self, cam_idx):
        calib = self.cameras[cam_idx]["camera"].as_dict()
        calib["rvec_cam"] = self.cameras[cam_idx]["R"]
        calib["tvec_cam"] = self.cameras[cam_idx]["t"]
        calib["projection_model"] = self.cameras[cam_idx]["camera"].projection_model
        return calib

    def created_cam_through_mirror(self, cam_idx, mirror) -> tuple[Camera, RigidTransform]:
        calib = created_cam_through_mirror(self.get_cam_as_dict(cam_idx), mirror)
        return (
            Camera(calib['A'], calib['k'], xi=calib.get('xi', 0), projection_model=calib.get('projection_model', 'perspective')),
            RigidTransform(
                rotation=R.from_rotvec(calib['rvec_cam'].reshape((3,))),
                translation=calib['tvec_cam'].reshape(1, 3),
            )
        )

    def project(self, X, offsets=None, cam_idx=None, check_inverse = False, fastmath=False):
        # Project points in space of shape np.array((..., 3)) to all cameras.
        # Returns image coordinates np.array((N_CAMS, ..., 2))

        X_shape = X.shape
        assert X_shape[-1] == 3, f"Vectors have to be in 3d-space, last dimension was {X_shape[-1]}"
        X = X.reshape(-1, 3)

        if cam_idx is None:
            cam_idx = np.arange(len(self.cameras))
            cam_shape = (len(cam_idx),)
        elif isinstance(cam_idx, Iterable):
            cam_idx = list(cam_idx)
            cam_shape = (len(cam_idx),)
        else:
            cam_idx = [cam_idx]
            cam_shape = ()
        if offsets is None:
            offsets = np.full(shape=len(cam_idx), fill_value = None)

        x = []
        for ci, o in zip(cam_idx, offsets):
            X_cam = self.camsystem_to_cam(X, ci)
            x.append(self.cameras[ci]['camera'].space_to_sensor(X_cam, o, check_inverse=check_inverse, fastmath=fastmath))
        x = self.get_xp().array(x)

        return x.reshape((*cam_shape, *X_shape[0:-1],2))

    def camsystem_to_cam(self, X_world, cam_idx, normalize=False):
        X_world_shape = X_world.shape

        # TODO: Rewrite this to just keep dimensions
        if len(X_world_shape) != 2:
            assert X_world_shape[-1] == 3, "Input vector must have dimension 3"
            X_world = X_world.reshape(-1, 3)

        X_cam = X_world @ self.cameras[cam_idx]['R'].T + self.cameras[cam_idx]['t']

        if normalize:
            X_cam /= np.linalg.norm(X_cam, axis=-1, keepdims=True)

        if len(X_world_shape) != 2:
            X_cam = X_cam.reshape(X_world_shape)

        return X_cam

    def get_camsystem_to_cam_transformation(self, cam_idx) -> RigidTransform:
        from bbo.geometry import RigidTransform
        return RigidTransform(rotation=self.cameras[cam_idx]['R'], translation=self.cameras[cam_idx]['t'],
                              rotation_type="matrix")

    def get_camera_positions(self):
        return np.array([- c['t'] @ c['R'] for c in self.cameras])

    def project_dir(self, V, offsets=None):
        # Project directions in space of shape np.array((..., 3)) to all cameras.
        # Returns image coordinates np.array((N_CAMS, ..., 2))
        # Use this if only a direction from teh camera is known and the camera translation is negligible, e.g.
        #  for objects far away from omnidirectional cameras
        if offsets is None:
            offsets = [None] * len(self.cameras)

        V_shape = V.shape
        V = V.reshape(-1, 3)
        x = []

        for c, o in zip(self.cameras, offsets):
            coords_cam = V @ c['R'].T
            x.append(c['camera'].space_to_sensor(coords_cam, o))

        return np.asarray(x).reshape((len(self.cameras),) + V_shape[0:-1] + (2,))

    def get_camera_lines(self, x, offsets=None, use_geometry=False):
        # Get camera lines corresponding to image coordinates in shape np.array((N_CAMS, ..., 2)) for all cameras.
        # Returns directions from camera np.array((N_CAMS, ..., 3)) and camera positions np.array((N_CAMS, ..., 3))
        #  in world coordinates (for direct triangulation)
        if offsets is None:
            offsets = [None] * len(self.cameras)

        x_shape = x.shape
        x = x.reshape((x_shape[0], -1, 2))

        V, P = [], []
        for i, o in enumerate(offsets):
            V_tmp, P_tmp = self.get_camera_lines_cam(x[i], i, o)
            V.append(V_tmp)
            P.append(P_tmp)
        V, P = np.array(V).reshape(x_shape[0:-1] + (3,)), np.array(P).reshape(x_shape[0:-1] + (3,))
        if use_geometry:
            return Line(position=P, direction=V)
        return V, P

    def get_camera_lines_cam(self, x, cam_idx, offset=None, use_geometry=False):
        # Get camera lines corresponding to image coordinates in shape np.array((..., 2)) for camera cam_idx.
        # Returns directions from camera np.array((..., 3)) and camera position (tiles to dirs) np.array((..., 3))
        #  in world coordinates.
        # This differes from Camera.sensor_to_space in the translation to world coordinates and the cam pos output
        x_shape = x.shape
        x = x.reshape(-1, 2)
        #TODO documentation is incorrect, does only allow flattened arrays
        c = self.cameras[cam_idx]
        V = c['camera'].sensor_to_space(x, offset) @ c['R']
        P = np.tile(- c['t'] @ c['R'], (x.shape[0], 1))
        V, P = V.reshape(x_shape[0:-1] + (3,)), P.reshape(x_shape[0:-1] + (3,))
        if use_geometry:
            return Line(position=P, direction=V)
        return V, P

    def triangulate_3derr(self, x, offsets=None):
        # Triangulate image coordinates in shape np.array((N_CAMS, ..., 2)) by finding the closest point to camera lines
        # Returns 3d points np.array((..., 3)) in world coordinates.
        x_shape = x.shape
        x = x.reshape((x_shape[0], -1, 2))

        V, P = self.get_camera_lines(x, offsets)

        X = np.full(V.shape[1:], np.nan)

        #Keeped old version for now, if we find any problems with the new code
        vectorized = True
        if vectorized:
            # Swap axes for compatibility
            P_swapped = np.swapaxes(P, 0, 1)  # Shape: (n, m, d) -> (m, n, d)
            V_swapped = np.swapaxes(V, 0, 1)  # Shape: (n, m, d) -> (m, n, d)

            # Identify valid columns
            valid_columns = np.count_nonzero(~np.isnan(V_swapped[:, :, 1]), axis=1) > 1  # Shape: (m,)

            # Compute intersections for valid columns
            X[valid_columns] = intersect(P_swapped[valid_columns], V_swapped[valid_columns])
        else:
            for i, Xp in enumerate(X):
                if np.count_nonzero(~np.isnan(V[:, i, 1])) > 1:
                    X[i] = intersect(P[:, i, :], V[:, i, :]).T

        return X.reshape(x_shape[1:-1] + (3,))

    def triangulate_repro(self, x, offsets=None):
        X = self.triangulate_3derr(x, offsets)

        x_shape = x.shape
        x = x.reshape((x_shape[0], -1, 2))
        X = X.reshape(-1, 3)

        for i_point in range(x.shape[1]):
            if np.any(np.isnan(X[i_point])):
                X[i_point] = np.nan
            else:
                res = least_squares(self.repro_error, X[i_point],
                                    method='lm',
                                    verbose=0,
                                    args=[x[:, i_point]],
                                    kwargs={'offsets': offsets, "ravel": True, "nan_to_zero": True, "fastmath": True})
                X[i_point] = res.x

        return X.reshape(x_shape[1:-1] + (3,))

    def repro_error(self, X, x_orig, offsets=None, ravel=False, nan_to_zero=False, fastmath=False):
        err = self.project(X, offsets, fastmath=fastmath) - x_orig
        if nan_to_zero:
            err[np.isnan(err)] = 0
        if ravel:
            err = err.ravel()
        return err

    def triangulate(self, x, offsets=None):
        # Triangulate image coordinates in shape np.array((N_CAMS, ..., 2)).
        # Returns 3d points np.array((..., 3)) in world coordinates.
        return self.triangulate_repro(x, offsets)

    def triangulate_unsorted(self, AB, offsets=None, linedist_thres=0.2, method='all_pairs', return_info=False,
                             cluster_dist=None, min_cams=2, exclusive=True, max_points=None,
                             discard_ambiguities=True, max_main_points=12):
        """
        Triangulates image coordinates whose order does not match between cameras, i.e. without knowing which
        coordinate of one camera belongs to which of another. Cameras may have different numbers of coordinates,
        miss points, and have coordinates that are no common point at all.

        Two methods:

        method='all_pairs' (default; the approach of the multitrackpy LED tracker, helper.triangulate_bundles)
            All cameras are treated alike.
            1. Every pair of cameras proposes points: two of their lines that pass closer than linedist_thres, in
               front of both cameras.
            2. Proposals closer than cluster_dist are the same point.
            3. Each point is intersected from the lines of all its cameras. Lines further than linedist_thres from
               the result are dropped and the point is computed again.
            4. Points are sorted by the number of cameras that see them, then by how well their lines meet. With
               `exclusive`, every image coordinate is used for one point only, best points first. This removes
               most ghost points (lines of two different points that happen to pass each other).

        method='main_camera' (the former triangulate_nopointcorr, results unchanged)
            1. The camera with the most image coordinates (among those with at most max_main_points) is the main
               camera. Each of its coordinates is one point; other points are not found.
            2. For each main line, each other camera contributes its closest line, if that is closer than
               linedist_thres. With discard_ambiguities, a line that is the closest one for several main lines
               is used for none of them.
            3. Each point is intersected from the lines collected for it.

        Differences that matter when choosing:

        ============================  ================================  =====================================
                                      all_pairs                         main_camera
        ============================  ================================  =====================================
        Point not seen by one camera  found from the others             lost if that is the main camera
        Lines of the other cameras    have to meet each other           only compared with the main line
        linedist_thres                distance of the lines             distance times the sine of the angle
                                                                        between the lines (helper.
                                                                        get_line_dist): wider for cameras
                                                                        looking in similar directions
        Point behind a camera         rejected                          accepted
        Result checked                every line within linedist_thres  no
                                      of the point
        Many image coordinates        all are used                      cameras with more than
                                                                        max_main_points are no main camera;
                                                                        if all have more: no result
        Order of the points           most cameras first                order of the main camera
        NaN rows in AB                ignored                           count as coordinates of the camera,
                                                                        never match
        Unique to the method          cluster_dist, min_cams,           discard_ambiguities, max_main_points
                                      exclusive, max_points
        ============================  ================================  =====================================

        On synthetic data (docs/triangulate_unsorted.md) all_pairs finds more points and, with three or more
        cameras, fewer false ones, most clearly when image coordinates are missing or there is clutter. With two
        cameras no method can reject a ghost point by a third view. Use main_camera to reproduce earlier results.

        :param AB: per camera, image coordinates of shape (M_i, 2) (list, or array (N_CAMS, M, 2))
        :param offsets: per camera, sensor offset (or None)
        :param linedist_thres: max distance of two camera lines that may see the same point (see the table)
        :param method: 'all_pairs' or 'main_camera'
        :param return_info: also return which image coordinate of each camera belongs to each point, and the rms
            distance of the camera lines from the point
        :param cluster_dist: all_pairs: proposals closer than this are the same point (default: linedist_thres)
        :param min_cams: all_pairs: min number of cameras that have to see a point
        :param exclusive: all_pairs: use every image coordinate for at most one point
        :param max_points: all_pairs: return at most this many points (the best ones)
        :param discard_ambiguities: main_camera: see step 2
        :param max_main_points: main_camera: cameras with more image coordinates cannot be the main camera
        :return: points (K, 3) in world coordinates.
            With return_info: (points, idx (K, N_CAMS) index into AB[i_cam] or -1, residual (K,))
        """
        if offsets is None:
            offsets = [None] * len(self.cameras)
        if method == 'main_camera':
            points, idx, residual = self._triangulate_main_camera(AB, offsets, linedist_thres, discard_ambiguities,
                                                                  max_main_points)
            return (points, idx, residual) if return_info else points
        if method != 'all_pairs':
            raise ValueError(f"Unknown method {method!r}, use 'all_pairs' or 'main_camera'")
        origins = self.get_camera_positions().reshape(-1, 3)
        directions, valid_idx = [], []
        for i_cam, (ab, offset) in enumerate(zip(AB, offsets)):
            ab = np.asarray(ab, dtype=float).reshape(-1, 2)
            valid = np.flatnonzero(~np.any(np.isnan(ab), axis=1))
            valid_idx.append(valid)
            if len(valid) == 0:
                directions.append(np.zeros((0, 3)))
            else:
                directions.append(self.get_camera_lines_cam(ab[valid], i_cam, offset)[0])
        points, idx, residual = triangulate_bundles(origins, directions, linedist_thres, cluster_dist, min_cams,
                                                    exclusive, max_points)
        if not return_info:
            return points
        for i_cam, valid in enumerate(valid_idx):  # back to indices into AB
            found = idx[:, i_cam] >= 0
            idx[found, i_cam] = valid[idx[found, i_cam]]
        return points, idx, residual

    def triangulate_nopointcorr(self, AB, offsets=None, linedist_thres=0.2, discard_ambiguities=True, max_points=12):
        """
        Deprecated: former name of triangulate_unsorted(..., method='main_camera'), with its former arguments and
        results. max_points is max_main_points there: cameras with more image coordinates cannot be the main camera.
        """
        warnings.warn("Camerasystem.triangulate_nopointcorr is deprecated. For the same result use "
                      "triangulate_unsorted(AB, offsets, linedist_thres, method='main_camera', "
                      "discard_ambiguities=..., max_main_points=<max_points>); the default method of "
                      "triangulate_unsorted is a different one.", DeprecationWarning, stacklevel=2)
        return self.triangulate_unsorted(AB, offsets, linedist_thres, method='main_camera',
                                         discard_ambiguities=discard_ambiguities, max_main_points=max_points)

    def _triangulate_main_camera(self, AB, offsets, linedist_thres, discard_ambiguities, max_main_points):
        # method='main_camera' of triangulate_unsorted. Returns points (K, 3), idx (K, N_CAMS), residual (K,)
        empty = np.zeros((0, 3)), np.zeros((0, len(AB)), dtype=int), np.zeros(0)
        n_AB = np.array([ab.shape[0] for ab in AB])
        if np.sum(n_AB > 0) < 2:
            return empty

        max_mask = n_AB <= max_main_points
        if not np.any(max_mask):
            return empty
        main_cam_idx = np.where(n_AB == np.max(n_AB[max_mask]))[0][0]
        if n_AB[main_cam_idx] == 0:
            return empty

        cam_bases = np.full((len(AB), 3), fill_value=np.nan)

        full_ab = np.full((len(AB), n_AB[main_cam_idx], 2), fill_value=np.nan)
        full_ab[main_cam_idx] = AB[main_cam_idx]
        idx = np.full((n_AB[main_cam_idx], len(AB)), -1)  # image coordinate of each camera used for each point
        idx[:, main_cam_idx] = np.arange(n_AB[main_cam_idx])

        full_dirs = np.full((len(AB), n_AB[main_cam_idx], 3), fill_value=np.nan)
        full_dirs[main_cam_idx, :, :], cb = self.get_camera_lines_cam(AB[main_cam_idx],
                                                                      main_cam_idx,
                                                                      offsets[main_cam_idx])
        cam_bases[main_cam_idx, :] = cb[0]

        for (iC, (ab, offset)) in enumerate(zip(AB, offsets)):
            if iC == main_cam_idx:
                continue
            if ab.shape[0] == 0:
                continue
            dirs, cb = self.get_camera_lines_cam(ab, iC, offset)

            cam_bases[iC] = cb[0]

            distances = np.array([[get_line_dist(cam_bases[main_cam_idx], full_dirs[main_cam_idx, i, :], cam_bases[iC],
                                                 dirs[j]) for j in range(dirs.shape[0])] for i in
                                  range(full_dirs.shape[1])])

            connectmat = np.all([distances < linedist_thres,
                                 np.equal(distances, np.min(distances, axis=1)[:, np.newaxis]),
                                 # np.equal(distances,np.min(distances,axis=0)[np.newaxis,:])
                                 ], axis=0)
            if discard_ambiguities:
                connectmat[:, np.sum(connectmat, axis=0) > 1] = False  # Discard ambiguities

            corrs = np.array(np.where(connectmat))

            if corrs.shape[1] == 0:
                continue

            full_ab[iC, corrs[0], :] = ab[corrs[1]]
            # print(full_ab[iC])
            full_dirs[iC, corrs[0], :] = dirs[corrs[1].T]
            idx[corrs[0], iC] = corrs[1]
        if full_dirs.shape[1] == 0:
            return empty

        #Broadcasting appears to be slower and is currently insufficiently tested.
        broadcast = False
        if broadcast:
            full_dirs = np.swapaxes(full_dirs, 0, 1)
            points = intersect(cam_bases[np.newaxis], full_dirs)
        else:
            points = np.array([intersect(cam_bases, full_dirs[:, i, :]) for i in range(full_dirs.shape[1])])
        found = ~np.any(np.isnan(points), axis=1)
        points, idx = points[found], idx[found]
        residual = np.zeros(len(points))
        for k, i in enumerate(np.flatnonzero(found)):
            used = idx[k] >= 0
            dirs = full_dirs[used, i] / np.linalg.norm(full_dirs[used, i], axis=1, keepdims=True)
            v = points[k] - cam_bases[used]
            residual[k] = np.sqrt(np.mean(np.sum((v - np.sum(v * dirs, axis=1, keepdims=True) * dirs) ** 2, axis=1)))
        return points, idx, residual

    @staticmethod
    def load(filename: str | Path, unit=None):
        filename = Path(filename)
        calibration = Camerasystem.load_dict(filename)
        calibration = Camerasystem.adjust_calibration_unit(calibration, unit)
        return Camerasystem.from_calibs(calibration["calibs"],
                                        unit=calibration["board_params"]["unit"])

    @staticmethod
    def adjust_calibration_unit(calibration, unit):
        if "board_params" not in calibration:
            # warnings.warn("Unit of calibration could not be determined! Returning as is. Avoid this message by adding a"
            #               " unit in calibration['board_params']['unit'].")
            calibration["board_params"] = {"unit": None}
            return calibration
        elif "unit" not in calibration["board_params"]:
            # warnings.warn("Unit of calibration could not be determined! Returning as is. Avoid this message by adding a"
            #               " unit in calibration['board_params']['unit'].")
            calibration["board_params"]["unit"] = None
            return calibration
        elif unit is None:
            return calibration


        factor_dict = {"m": 1, "cm": 0.01, "mm": 0.001}

        factor = factor_dict[calibration["board_params"]["unit"]]/factor_dict[unit]
        calibration["board_params"]["unit"] = unit
        for calib in calibration["calibs"]:
            calib["tvec_cam"] *= factor
        for key in calibration["board_params"]:
            if key.endswith("_real"):
                calibration["board_params"][key] *= factor
        if "info" in calibration:
            calibration["info"]["tvecs_boards"] = (np.asarray(calibration["info"]["tvecs_boards"]) * factor).tolist()

        return calibration

    @staticmethod
    def load_dict(filename: str | Path):
        filename = Path(filename)
        if filename.suffix == '.npy':
            calibration = np.load(filename.as_posix(), allow_pickle=True)[()]
        elif filename.suffix == '.yml':
            with open(filename, 'r') as stream:
                calibration = yaml.safe_load(stream)
            calibration["calibs"] = collection_to_array(calibration["calibs"])
        else:
            raise ValueError(f"Unsupported file format: {filename.suffix} for {filename}. Supported formats are .npy and .yml.")
        for calib in calibration["calibs"]:
            if "projection_model" not in calib:
                calib["projection_model"] = "perspective"
        return calibration


    @staticmethod
    def from_calibcam_file(filename: str | Path):
        filename = Path(filename)

        cs = Camerasystem()
        calib = np.load(filename.as_posix(), allow_pickle=True)[()]

        for i in range(len(calib['RX1_fit'])):
            A = np.array([
                [calib['A_fit'][i][0], 0, calib['A_fit'][i][1]],
                [0, calib['A_fit'][i][2], calib['A_fit'][i][3]],
                [0, 0, 1]
            ])

            cs.add_camera(A,
                          calib['k_fit'][i],
                          calib['RX1_fit'][i],
                          calib['tX1_fit'][i] * calib['square_size_real']
                          )

        return cs

    @staticmethod
    def from_calibs(calibs, unit=None):
        cs = Camerasystem(unit=unit)

        for calib in calibs:
            cs.add_camera(
                calib['A'],
                calib['k'],
                R.from_rotvec(calib['rvec_cam'].reshape((3,))).as_matrix(),
                calib['tvec_cam'].reshape(1, 3),
                xi=calib.get('xi', 0),
                projection_model=calib.get('projection_model', 'perspective'))

        return cs

    @staticmethod
    def from_mcl(mc):
        cs = Camerasystem()

        for i_cal, cal in enumerate(mc['cal']):
            sc = cal['scaling']
            sp = cal['scale_pixels']
            ic = cal['icent']
            ss = cal['sensorsize']
            cam_matrix = np.array([
                [sc[0] * sp, sc[2] * sp, ic[0] * sp + (ss[0] + 1) / 2],
                [0, sc[1] * sp, ic[1] * sp + (ss[1] + 1) / 2],
                [0, 0, 1],
            ])

            if not cal['distortion_coefs'][5] == 0:
                print('Unsupported distortion!')
                exit()

            cs.add_camera(cam_matrix,
                          cal['distortion_coefs'][0:5],
                          mc['Rglobal'][i_cal].T,
                          (-mc['Tglobal'][i_cal] @ mc['Rglobal'][i_cal]).reshape(1, 3)
                          )
        return cs

    def __deepcopy__(self, memo):
        # TODO: Add property to make class copyable. Currently, deepcopy encountering this class throws an error because
        #  it tries to pickle numpy
        memo[id(self)] = self
        return self


def strip_calibs(calibs) -> list[dict]:
    # Strips the calibration down to the minimal info necessary by calibcamlib and calibcam
    calibs_new = []
    parameters = ["A", "k", "xi", "rvec_cam", "tvec_cam"]
    optional_parameters = ["projection_model"]
    for c in calibs:
        calib_new = {}
        for param in parameters:
            calib_new[param] = c[param]
        for param in optional_parameters:
            if param in c:
                calib_new[param] = c[param]
            else:
                logger.log(logging.WARNING, f"Deprecated Calibration format, parameter '{param}' is missing from calibration dictionary")
        calibs_new.append(calib_new)
    return calibs_new


def created_cam_through_mirror(calib, mirror):
    calib = deepcopy(calib)
    headcam2headcammirrored = mirror
    headcam2subcam_trafo = RigidTransform(rotation=R.from_rotvec(calib["rvec_cam"].copy()),
                                          translation=calib["tvec_cam"].copy())
    subcam2subcammirrored = AffineTransformation(Reflection(normal=np.array([1, 0, 0])))
    cam_trafo = RigidTransform.from_matrix(  # Convert to RigidTransformation
        (subcam2subcammirrored * headcam2subcam_trafo * headcam2headcammirrored).as_matrix())
    calib["rvec_cam"] = cam_trafo.get_rotation().as_rotvec().reshape((3,))
    calib["tvec_cam"] = cam_trafo.get_translation().reshape((3,))
    calib["A"][0, 0] *= -1
    return calib
