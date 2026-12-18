"""Fixed settings shared by the two historical stages."""

from types import SimpleNamespace

cfgs = SimpleNamespace(
    num_view=300,
    num_angle=12,
    num_depth=4,
    m_point=1024,
    graspness_threshold=0.1,
    grasp_max_width=0.1,
    objectness_loss_weight=1,
    graspness_loss_weight=10,
    view_loss_weight=100,
    angle_loss_weight=1,
    depth_loss_weight=1,
    score_loss_weight=1,
    width_loss_weight=10,
)
