"""Hardware-free task identities and final-result contracts for collection."""

GRASP_TASKS = {
    'grasp_bag': {'label': '抓袋', 'object_kind': 'bag',
                  'result_status': 'bag_pick_transfer_release_verified', 'home_path': ('home',)},
    'grasp_bottle': {'label': '抓瓶', 'object_kind': 'bottle',
                     'result_status': 'bottle_pick_transfer_release_verified',
                     'home_path': ('transfer_release', 'homing')},
}


def grasp_task(action):
    if action not in GRASP_TASKS:
        raise ValueError('采集仅支持 grasp_bag 和 grasp_bottle')
    return GRASP_TASKS[action]


def waiting_for_placement(job):
    if job.get('state')!='running' or job.get('cancel_requested') or job.get('recipient_released'):
        return False
    return job.get('grasp_verified') is True and (
        job.get('phase')=='waiting_for_recipient' or
        (job.get('action')=='grasp_bag' and job.get('phase')=='waiting_for_placement'))


def placement_return_completed(result):
    return isinstance(result, dict) and (
        result.get('status') == 'path1_reached' or
        (result.get('status') == 'path1_motion_completed' and
         result.get('position_accuracy_checked') is False))


def completed_grasp_home(result, action):
    task = grasp_task(action)
    if not isinstance(result, dict) or result.get('status') != task['result_status']:
        return None
    if action == 'grasp_bottle':
        transfer = result.get('transfer_release')
        if not isinstance(transfer, dict) or transfer.get('status') != 'bottle_fixed_basket_release_completed':
            return None
        returned = transfer.get('placement_return')
        if not placement_return_completed(returned):
            return None
    home = result
    for key in task['home_path']:
        if not isinstance(home, dict):
            return None
        home = home.get(key)
    return home if isinstance(home, dict) and home.get('status') == 'zero_reached' else None
