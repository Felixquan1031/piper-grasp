"""Task planning ceilings, independent of physical and emergency-hold limits."""
import math

MAX_PLANNED_J5_DEG = 50.
MIN_PLANNED_J5_DEG = -MAX_PLANNED_J5_DEG


class PlannedJ5LimitError(ValueError):
    pass


def require_planned_j5(joint_path, context='规划轨迹', *, upper_only=False):
    for index, point in enumerate(joint_path):
        try:
            values = [float(value) for value in point]
        except (TypeError, ValueError) as error:
            raise ValueError(f'{context}必须包含有效的六轴关节角') from error
        if len(values) != 6 or not all(math.isfinite(value) for value in values):
            raise ValueError(f'{context}必须包含有效的六轴关节角')
        j5 = values[4]
        if j5 > MAX_PLANNED_J5_DEG + 1e-9:
            raise PlannedJ5LimitError(f'{context}第{index + 1}点 J5={j5:.6f}°，不能超过 {MAX_PLANNED_J5_DEG:+g}°')
        if not upper_only and j5 < MIN_PLANNED_J5_DEG - 1e-9:
            raise PlannedJ5LimitError(f'{context}第{index + 1}点 J5={j5:.6f}°，不能低于 {MIN_PLANNED_J5_DEG:g}°')
