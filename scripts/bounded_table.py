"""Table occupancy clipped at the configured edges in base coordinates."""
import numpy as np
import fcl
from scipy.spatial import ConvexHull


def convex_object(vertices):
    vertices=np.asarray(vertices,float)
    hull=ConvexHull(vertices)
    triangles=hull.simplices.copy()
    for i,(a,b,c) in enumerate(triangles):
        if np.dot(np.cross(vertices[b]-vertices[a],vertices[c]-vertices[a]),hull.equations[i,:3])<0:
            triangles[i]=[a,c,b]
    faces=np.column_stack([np.full(len(triangles),3),triangles]).ravel()
    return fcl.CollisionObject(fcl.Convex(vertices,len(hull.simplices),faces),fcl.Transform())


class BoundedTable:
    def __init__(self,config,plane=None):
        spec=config['table_workspace']
        self.rear=float(spec['rear_edge_x_m'])
        self.edge_margin=float(spec['edge_margin_m'])
        if not np.isfinite([self.rear,self.edge_margin]).all() or not -.2<=self.rear<=0 or not .01<=self.edge_margin<=.05:
            raise ValueError('桌沿配置无效：后沿 x 限于 -0.20–0 m，边缘余量限于 0.01–0.05 m')
        if spec.get('basis')!='user_confirmed_base_at_rear_edge':
            raise ValueError('缺少基座位于释放侧桌沿的布置信息')
        side=spec.get('side_edge_y_m')
        if side is not None and (type(side) not in (float,int)
                                 or not np.isfinite(side) or not 0.<side<5.-self.edge_margin):
            raise ValueError('桌面正 Y 侧沿必须是有限的基座坐标')
        self.side_limit=5. if side is None else side+self.edge_margin
        plane=plane or {'normal':[0.,0.,1.],'offset':0.}
        self.normal=np.asarray(plane['normal'],float);self.offset=float(plane['offset'])
        if self.normal.shape!=(3,) or not np.isfinite(self.normal).all() or not np.isfinite(self.offset) or self.normal[2]<.95 or abs(np.linalg.norm(self.normal)-1)>.01:
            raise ValueError('桌面平面无效')
        self._objects={}

    def solid(self,clearance_m=.015):
        key=float(clearance_m)
        if key not in self._objects:
            # +/-5 m is beyond this arm's entire workspace, including the bag.
            vertices=[]
            for x in (self.rear-self.edge_margin,5.):
                for y in (-5.,self.side_limit):
                    top=(key-self.offset-self.normal[0]*x-self.normal[1]*y)/self.normal[2]
                    vertices.extend([[x,y,-5.],[x,y,top]])
            self._objects[key]=convex_object(vertices)
        return self._objects[key]

    def collides(self,obj,clearance_m=.015):
        return bool(fcl.collide(obj,self.solid(clearance_m)))

    def collides_vertices(self,vertices,clearance_m=.015,collision_object=None):
        """Check the clipped plane cheaply, with FCL for ambiguous crossings.

        Meshes wholly outside an edge or above the clearance plane are clear.
        FCL covers face/edge intersections when the vertices straddle them.
        """
        vertices=np.asarray(vertices,float)
        if (vertices.ndim!=2 or vertices.shape[1:]!=(3,)
                or not np.isfinite(vertices).all() or not np.isfinite(clearance_m)):
            raise ValueError('桌面碰撞顶点必须是有限三维点')
        boundary=self.rear-self.edge_margin
        heights=vertices@self.normal+self.offset
        front=vertices[:,0]>=boundary
        inside=vertices[:,1]<=self.side_limit
        low=heights<=clearance_m
        if np.any(front&inside&low):return True
        if not front.any() or not inside.any() or not low.any():return False
        obj=collision_object if collision_object is not None else convex_object(vertices)
        return self.collides(obj,clearance_m)
