"""Original Scene decision rules applied to CUDA narrow-phase query results."""


def neighbour_collision_result(sample,*,stop_on_first=False):
    problems=[];cameras=[];camera=float('inf');closest=999.;link=None
    for obstacle in sample['mesh_collision'].get('obstacles',[]):
        name=obstacle['id'];distance=float(obstacle['camera_can_clearance_m'])
        camera=min(camera,distance)
        if distance<.003:cameras.append('camera:obstacle:'+name)
        for part,distance in obstacle['can_distances'].items():
            if distance<closest:closest=distance;link=part
            if distance<.002:problems.append('obstacle:'+name+':'+part)
        carried=obstacle.get('attached_clearance_m')
        if carried is not None and carried<.002:problems.append('attached:obstacle:'+name)
    if stop_on_first:problems=(cameras+problems)[:1]
    else:problems+=cameras
    return {'problems':problems,'camera_obstacle_clearance_m':camera,
            'closest_arm_obstacle_m':closest,'closest_link':link}


def collision_result(sample, allowed_can_contacts=(), *, stop_on_first=False,
                     camera_target_check_enabled=True):
    data=sample['mesh_collision']
    neighbours=neighbour_collision_result(sample)
    camera=min(float(data['camera_can_clearance_m']),neighbours['camera_obstacle_clearance_m'])
    policy=({} if camera_target_check_enabled else {
        'camera_target_collision_check_enabled':False,
        'camera_obstacle_clearance_m':(None if neighbours['camera_obstacle_clearance_m']==float('inf')
                                       else neighbours['camera_obstacle_clearance_m'])})
    def rejected(problem):
        return {'problems':[problem],'camera_can_clearance_m':camera,
                'closest_arm_can_m':None,'closest_link':None,'checks_complete':False,**policy}
    camera_problems=[]
    if camera_target_check_enabled and data['camera_can_clearance_m']<.003:
        camera_problems.append('camera:can')
    if sample['camera_minimum_z']<.015:camera_problems.append('camera:table')
    camera_problems.extend(problem for problem in neighbours['problems'] if problem.startswith('camera:'))
    if stop_on_first and camera_problems:return rejected(camera_problems[0])
    problems=[];closest=999.;closest_link=None
    for name,distance in data['can_distances'].items():
        if name!='base_link' and sample['minimum_z'][name]<.015:
            if stop_on_first:return rejected('table:'+name)
            problems.append('table:'+name)
        if name not in allowed_can_contacts:
            if distance<closest:closest=distance;closest_link=name
            if distance<.002:
                if stop_on_first:return rejected('can:'+name)
                problems.append('can:'+name)
    for problem in neighbours['problems']:
        if problem.startswith('camera:'):continue
        if stop_on_first:return rejected(problem)
        problems.append(problem)
    if neighbours['closest_arm_obstacle_m']<closest:
        closest=neighbours['closest_arm_obstacle_m'];closest_link=neighbours['closest_link']
    for first,second in data['self_collisions']:
        problem='self:'+first+':'+second
        if stop_on_first:return rejected(problem)
        problems.append(problem)
    if not stop_on_first:problems.extend(camera_problems)
    return {'problems':problems,'camera_can_clearance_m':camera,
            'closest_arm_can_m':float(closest),'closest_link':closest_link,**policy}
