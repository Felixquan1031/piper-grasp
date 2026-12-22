"""Exact FCL minima for a high-table scene with updated object transforms."""
import fcl
import numpy as np


def _bounds(vertices):
    v = np.asarray(vertices, float)
    if v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all():
        raise RuntimeError('碰撞包围盒顶点无效')
    return v.min(axis=0), v.max(axis=0)


def _world_box(obj, center, half):
    rotation = obj.getRotation()
    middle = rotation @ center + obj.getTranslation()
    radius = np.abs(rotation) @ half
    return middle - radius, middle + radius


def _minimum(left, right, a, b):
    # Enclosing boxes give lower bounds only. Never report a box gap as the
    # actual clearance. Resolve all overlapping boxes, including ties at zero.
    separation = np.maximum(a[:, None, 0] - b[None, :, 1], b[None, :, 0] - a[:, None, 1])
    lower = np.linalg.norm(np.maximum(separation, 0.), axis=-1).ravel()
    if not np.isfinite(lower).all():
        raise RuntimeError('碰撞包围盒距离无效')
    best = np.inf
    for index in np.argsort(lower):
        if lower[index] > max(best, 0.) + 1.e-6:  # roundoff allowance in metres
            break
        i, j = divmod(index, len(right))
        distance = fcl.distance(left[i], right[j])
        if not np.isfinite(distance):
            raise RuntimeError('碰撞精确距离无效')
        best = min(best, distance)
    return best


class ClearancePairs:
    """Reuse patch geometry only. Poses and clearances are always measured anew."""
    def __init__(self, patch_vertices):
        self._patch_boxes = []
        for vertices in patch_vertices:
            low, high = _bounds(vertices)
            self._patch_boxes.append(((low + high) / 2, (high - low) / 2))

    def minimums(self, scene, patches):
        if len(patches) != len(self._patch_boxes):
            raise RuntimeError('凸起包围盒与场景数量不符')
        names = list(scene.objects)
        links = [scene.objects[name] for name in names]
        bounds = [_bounds(scene.vertices[name] @ obj.getRotation().T + obj.getTranslation())
                  for name, obj in zip(names, links)]
        camera = scene.camera_object
        size = np.asarray(scene.camera_dimensions_m, float)
        if size.shape != (3,) or not np.isfinite(size).all() or min(size) <= 0:
            raise RuntimeError('相机外壳尺寸无效')
        bounds.append(_world_box(camera, np.zeros(3), size / 2))
        boxes = np.asarray(bounds)
        # The camera is rigidly attached to gripper_base. Both still count
        # against every patch, along with all fingers and the stationary base.
        moving = [i for i, name in enumerate(names) if name != 'gripper_base']
        if not moving or not np.isfinite(boxes).all():
            raise RuntimeError('机械臂或相机包围盒无效')
        arm_gap = _minimum([links[i] for i in moving], [camera], boxes[moving], boxes[-1:])
        if not len(patches):
            return arm_gap, np.inf
        obstacles = np.array([_world_box(p, *box) for p, box in zip(patches, self._patch_boxes)])
        if not np.isfinite(obstacles).all():
            raise RuntimeError('凸起包围盒无效')
        patch_arm = _minimum(links + [camera], patches, boxes, obstacles)
        return arm_gap, patch_arm
